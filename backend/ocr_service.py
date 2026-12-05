import logging
import os
import re
import tempfile
import threading
from pathlib import Path

from PIL import Image

from backend.runtime_paths import application_dir

logger = logging.getLogger(__name__)

_TARGET_SHORT_SIDE = 320
_MAX_AUTO_SCALE = 2.0
_MAX_PREPROCESS_AREA = 2_000_000
_RETRY_CONFIDENCE_THRESHOLD = 0.72
_SCALE_STEPS = (1.0, 1.5, 2.0)
_DEDUP_OVERLAP_THRESHOLD = 0.9
_DEDUP_SIMILAR_SIZE_RATIO = 1.35
_DEDUP_CHAR_WIDTH_RATIO = 0.45
_DEDUP_CHAR_ASPECT_RATIO = 1.25

# Vietnamese recognition model (PP-OCRv6 medium fine-tuned on Vietnamese).
_VI_REC_MODEL_NAME = "vi_PP-OCRv6_rec_infer.onnx"
_VI_DICT_NAME = "vi_PP-OCRv6_rec_dict.txt"
# Korean recognition model (PP-OCRv5 mobile, character list embedded in ONNX).
_KO_REC_MODEL_NAME = "korean_PP-OCRv5_rec_infer.onnx"
# Japanese recognition model (PP-OCRv6 small multilingual, kanji + kana).
_JA_REC_MODEL_NAME = "japan_PP-OCRv6_rec_small.onnx"

# Below this confidence the Chinese model is probably looking at a script it
# does not support (e.g. Hangul), so try the dedicated recognizers.
_CONFIDENT_OCR_SCORE = 0.85
_KOREAN_MIN_SCORE = 0.6
_JAPANESE_MIN_SCORE = 0.65

# Layout detection thresholds for the in-place overlay. Dense tables, slides
# and multi-column pages cannot be re-flowed paragraph-style without overlap,
# so the client falls back to plain text for them.
_COMPLEX_LAYOUT_MIN_REGIONS = 40
_LAYOUT_MAX_GAP_RATIO = 2.5
_LAYOUT_LONG_LINE_RATIO = 0.55
_LAYOUT_LONG_LINE_MIN_SHARE = 0.6

_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_HANGUL_CHAR_RE = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
_KANA_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
# Letters that only Vietnamese uses among Latin-script languages. Plain Latin-1
# accents (é, à, ê, ô...) are shared with French/Spanish and are not enough to
# decide that the screenshot is Vietnamese.
_VIETNAMESE_CHAR_RE = re.compile(r"[\u01a0\u01a1\u01af\u01b0\u0103\u0111\u1ea0-\u1ef9]")
_VIETNAMESE_VOWELS = (
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợ"
    "ùúủũụưừứửữựỳýỷỹỵ"
)
# The Vietnamese recognizer systematically reads lowercase "l" as uppercase "I"
# ("Ià" instead of "là"). Fix that confusion, but leave real "In"/"It" words alone.
_VI_IL_CONFUSION_RE = re.compile(rf"\bIl(?=[{_VIETNAMESE_VOWELS}])")
_VI_L_I_CONFUSION_RE = re.compile(rf"\bI(?=[{_VIETNAMESE_VOWELS}])")


def contains_cjk(text: str) -> bool:
    """Return True when the recognized text contains Han/Kana/Hangul characters."""
    return bool(_CJK_CHAR_RE.search(text or ""))


def contains_hangul(text: str) -> bool:
    """Return True when the recognized text contains Hangul syllables/Jamo."""
    return bool(_HANGUL_CHAR_RE.search(text or ""))


def contains_kana(text: str) -> bool:
    """Return True when the recognized text contains Hiragana/Katakana."""
    return bool(_KANA_CHAR_RE.search(text or ""))


def looks_vietnamese(text: str) -> bool:
    """Return True when text contains Vietnamese-only letters/tone marks."""
    return bool(_VIETNAMESE_CHAR_RE.search(text or ""))


def clean_vietnamese_text(text: str) -> str:
    """Undo the recognizer's ``l`` -> ``I`` confusion without touching other words."""
    text = _VI_IL_CONFUSION_RE.sub("l", text or "")
    return _VI_L_I_CONFUSION_RE.sub("l", text)


def _region_boxes(regions) -> list[tuple]:
    boxes = []
    for region in regions or []:
        points = region.get("points") or []
        if len(points) < 3:
            continue
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        boxes.append((min(xs), max(xs), min(ys), max(ys)))
    return boxes


def _group_layout_lines(boxes: list[tuple], median_height: float) -> list[list[tuple]]:
    ordered = sorted(boxes, key=lambda box: ((box[2] + box[3]) / 2, box[0]))
    lines: list[dict] = []
    for box in ordered:
        center = (box[2] + box[3]) / 2
        for line in lines:
            if abs(line["center"] - center) <= median_height * 0.5:
                line["boxes"].append(box)
                top = min(item[2] for item in line["boxes"])
                bottom = max(item[3] for item in line["boxes"])
                line["center"] = (top + bottom) / 2
                break
        else:
            lines.append({"center": center, "boxes": [box]})
    return [line["boxes"] for line in lines]


def detect_layout(regions) -> str:
    """Return ``"complex"`` when the OCR layout is not a single-column paragraph.

    Tables, slides/diagrams, forms and multi-column pages get ``"complex"`` so
    the overlay client can show plain text instead of drawing overlapping
    translations across unrelated text boxes.
    """
    count = len(regions or [])
    if count == 0:
        return "paragraph"
    if count >= _COMPLEX_LAYOUT_MIN_REGIONS:
        return "complex"

    boxes = _region_boxes(regions)
    if len(boxes) < 3:
        return "paragraph"
    heights = sorted(box[3] - box[2] for box in boxes)
    median_height = heights[len(heights) // 2] or 1e-6
    lines = _group_layout_lines(boxes, median_height)
    if len(lines) < 3:
        return "paragraph"

    max_gap = 0.0
    for line in lines:
        ordered = sorted(line, key=lambda box: box[0])
        for left, right in zip(ordered, ordered[1:]):
            max_gap = max(max_gap, right[0] - left[1])
    if max_gap / max(median_height, 1e-6) > _LAYOUT_MAX_GAP_RATIO:
        return "complex"

    widths = [
        max(box[1] for box in line) - min(box[0] for box in line) for line in lines
    ]
    max_width = max(widths) or 1e-6
    long_share = sum(
        1 for width in widths if width >= max_width * _LAYOUT_LONG_LINE_RATIO
    ) / len(widths)
    if long_share < _LAYOUT_LONG_LINE_MIN_SHARE:
        return "complex"
    return "paragraph"



def clear_text_regions(img: Image.Image, regions: list[dict]) -> Image.Image:
    """修复截图中的 OCR 文字区域，保留其余像素。"""
    import cv2
    import numpy as np

    mask = np.zeros((img.height, img.width), dtype=np.uint8)
    size = np.array(img.size)
    for region in regions:
        points = np.rint(np.asarray(region["points"]) * size).astype(np.int32)
        cv2.fillConvexPoly(mask, points, 255)

    source = img if img.mode == "L" else img.convert("RGB")
    cleared = Image.fromarray(cv2.inpaint(np.asarray(source), mask, 3, cv2.INPAINT_TELEA))
    if img.mode == "RGBA":
        cleared.putalpha(img.getchannel("A"))
    return cleared


class OCRService:
    """
    纯后端的 OCR 服务引擎，封装 RapidOCR，无任何 UI 依赖。
    """

    def __init__(self):
        self._engine = None
        self._vi_engine = None
        self._vi_checked = False
        self._ko_engine = None
        self._ko_checked = False
        self._ja_engine = None
        self._ja_checked = False
        self._loading_lock = threading.Lock()
        self._run_lock = threading.Lock()

    def is_loaded(self) -> bool:
        """OCR 模型是否已加载"""
        with self._loading_lock:
            return self._engine is not None

    def release(self) -> None:
        """释放 OCR 模型，回收内存"""
        with self._loading_lock:
            if self._engine is not None:
                self._engine = None
                logger.info("OCR 模型已释放")
            self._vi_engine = None
            self._vi_checked = False
            self._ko_engine = None
            self._ko_checked = False
            self._ja_engine = None
            self._ja_checked = False

    def _run_engine(self, engine, img):
        """Serialize RapidOCR ONNX inference calls across worker threads."""
        with self._run_lock:
            return engine(img)

    @staticmethod
    def _load_rapidocr(config_path: str):
        from rapidocr_onnxruntime import RapidOCR

        try:
            return RapidOCR(config_path=config_path)
        finally:
            try:
                os.remove(config_path)
            except OSError:
                pass

    def _ensure_engine(self):
        """懒加载 RapidOCR（中文/英文识别模型）"""
        with self._loading_lock:
            if self._engine is None:
                logger.info("首次加载 RapidOCR 模型...")
                config_path = self._create_rapidocr_config()
                self._engine = self._load_rapidocr(config_path)
                logger.info("RapidOCR 模型加载完成")
            return self._engine

    def _ensure_vi_engine(self):
        """懒加载越南语识别模型；模型缺失或损坏时回退为 None。"""
        with self._loading_lock:
            if self._vi_checked:
                return self._vi_engine
            self._vi_checked = True

            paths = self._vietnamese_model_paths()
            if paths is None:
                logger.info("未找到越南语 OCR 模型，仅使用中文/英文模型")
                return None

            rec_model, dict_path = paths
            logger.info("首次加载越南语 OCR 模型: %s", rec_model.name)
            try:
                config_path = self._create_rapidocr_config(
                    rec_model=rec_model,
                    rec_keys_path=dict_path,
                )
                self._vi_engine = self._load_rapidocr(config_path)
                logger.info("越南语 OCR 模型加载完成")
            except Exception:
                self._vi_engine = None
                logger.exception("越南语 OCR 模型加载失败，回退中文/英文模型")
            return self._vi_engine

    @staticmethod
    def _model_roots():
        # Source checkouts keep optional models under assets/ocr; the packaged
        # app uses models/rapidocr next to the executable.
        return [
            application_dir() / "models" / "rapidocr",
            Path(__file__).resolve().parents[1] / "assets" / "ocr",
        ]

    @classmethod
    def _vietnamese_model_paths(cls):
        """Resolve the bundled Vietnamese recognition model and charset."""
        for root in cls._model_roots():
            rec_model = root / _VI_REC_MODEL_NAME
            dict_path = root / _VI_DICT_NAME
            if rec_model.is_file() and dict_path.is_file():
                return rec_model, dict_path
        return None

    @classmethod
    def _korean_model_paths(cls):
        """Resolve the bundled Korean recognition model."""
        for root in cls._model_roots():
            rec_model = root / _KO_REC_MODEL_NAME
            if rec_model.is_file():
                return rec_model
        return None

    def _ensure_ko_engine(self):
        """懒加载韩语识别模型；模型缺失或损坏时回退为 None。"""
        with self._loading_lock:
            if self._ko_checked:
                return self._ko_engine
            self._ko_checked = True

            rec_model = self._korean_model_paths()
            if rec_model is None:
                logger.info("未找到韩语 OCR 模型，跳过韩语识别")
                return None

            logger.info("首次加载韩语 OCR 模型: %s", rec_model.name)
            try:
                config_path = self._create_rapidocr_config(rec_model=rec_model)
                self._ko_engine = self._load_rapidocr(config_path)
                logger.info("韩语 OCR 模型加载完成")
            except Exception:
                self._ko_engine = None
                logger.exception("韩语 OCR 模型加载失败，回退中文/英文模型")
            return self._ko_engine

    @classmethod
    def _japanese_model_paths(cls):
        """Resolve the bundled Japanese recognition model."""
        for root in cls._model_roots():
            rec_model = root / _JA_REC_MODEL_NAME
            if rec_model.is_file():
                return rec_model
        return None

    def _ensure_ja_engine(self):
        """懒加载日语识别模型；模型缺失或损坏时回退为 None。"""
        with self._loading_lock:
            if self._ja_checked:
                return self._ja_engine
            self._ja_checked = True

            rec_model = self._japanese_model_paths()
            if rec_model is None:
                logger.info("未找到日语 OCR 模型，跳过日语识别")
                return None

            logger.info("首次加载日语 OCR 模型: %s", rec_model.name)
            try:
                config_path = self._create_rapidocr_config(rec_model=rec_model)
                self._ja_engine = self._load_rapidocr(config_path)
                logger.info("日语 OCR 模型加载完成")
            except Exception:
                self._ja_engine = None
                logger.exception("日语 OCR 模型加载失败，回退中文/英文模型")
            return self._ja_engine


    @staticmethod
    def _create_rapidocr_config(rec_model=None, rec_keys_path=None) -> str:
        import rapidocr_onnxruntime
        import yaml

        package_dir = os.path.dirname(rapidocr_onnxruntime.__file__)
        source_config = os.path.join(package_dir, "config.yaml")
        with open(source_config, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        model_dir = application_dir() / "models" / "rapidocr"
        package_models = Path(package_dir) / "models"

        det_path = model_dir / "ch_PP-OCRv4_det_infer.onnx"
        if not det_path.is_file():
            det_path = package_models / det_path.name
        cls_path = model_dir / "ch_ppocr_mobile_v2.0_cls_infer.onnx"
        if not cls_path.is_file():
            cls_path = package_models / cls_path.name

        if rec_model is None:
            rec_path = model_dir / "ch_PP-OCRv4_rec_infer.onnx"
            if not rec_path.is_file():
                rec_path = package_models / rec_path.name
        else:
            rec_path = Path(rec_model)

        missing = [str(path) for path in (det_path, rec_path) if not path.is_file()]
        if rec_keys_path is not None and not Path(rec_keys_path).is_file():
            missing.append(str(rec_keys_path))
        if missing:
            raise FileNotFoundError(
                "RapidOCR model files are missing: " + ", ".join(missing)
            )

        config["Global"]["use_det"] = True
        config["Global"]["use_cls"] = False
        config["Global"]["use_rec"] = True
        config["Det"]["model_path"] = os.fspath(det_path)
        config["Det"]["box_thresh"] = 0.4
        config["Det"]["unclip_ratio"] = 1.8
        config["Rec"]["model_path"] = os.fspath(rec_path)
        config["Cls"]["model_path"] = os.fspath(cls_path)
        if rec_keys_path is not None:
            config["Rec"]["rec_keys_path"] = os.fspath(rec_keys_path)
        else:
            config["Rec"].pop("rec_keys_path", None)

        file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".yaml",
            prefix="translate-rapidocr-",
            encoding="utf-8",
            delete=False,
        )
        try:
            yaml.safe_dump(config, file, allow_unicode=True, sort_keys=False)
            return file.name
        finally:
            file.close()


    @staticmethod
    def _max_area_limited_scale(size: tuple) -> float:
        width, height = size
        area = max(1, width * height)
        return min(_MAX_AUTO_SCALE, max(1.0, (_MAX_PREPROCESS_AREA / area) ** 0.5))

    @staticmethod
    def _scale_step_floor(max_scale: float) -> float:
        for scale in reversed(_SCALE_STEPS):
            if scale <= max_scale + 1e-6:
                return scale
        return 1.0

    @classmethod
    def _choose_scale_factor(cls, size: tuple) -> float:
        width, height = size
        short_side = max(1, min(width, height))
        target_cap = min(_MAX_AUTO_SCALE, max(1.0, _TARGET_SHORT_SIDE / short_side))
        safe_cap = min(target_cap, cls._max_area_limited_scale(size))
        return cls._scale_step_floor(safe_cap)

    @classmethod
    def _next_scale_factor(cls, size: tuple, current_scale: float) -> float | None:
        safe_cap = cls._max_area_limited_scale(size)
        for scale in _SCALE_STEPS:
            if scale > current_scale + 1e-6 and scale <= safe_cap + 1e-6:
                return scale
        return None

    @classmethod
    def _preprocess_image(
        cls,
        img: Image.Image,
        scale_factor: float = None,
        keep_color: bool = False,
    ) -> tuple:
        gray = img.convert("L")
        w, h = gray.size
        if scale_factor is None:
            scale_factor = cls._choose_scale_factor((w, h))
        else:
            safe_cap = min(float(scale_factor), cls._max_area_limited_scale((w, h)))
            scale_factor = cls._scale_step_floor(safe_cap)

        source = img.convert("RGB") if keep_color else gray
        if scale_factor > 1.0:
            upscaled = source.resize(
                (
                    max(1, int(round(w * scale_factor))),
                    max(1, int(round(h * scale_factor))),
                ),
                Image.LANCZOS,
            )
        else:
            upscaled = source

        hist = gray.histogram()
        total = sum(hist)
        if total > 0:
            dark_px = sum(hist[:128])
            if dark_px > total * 0.5:
                upscaled = Image.eval(upscaled, lambda x: 255 - x)

        return upscaled.convert("RGB"), scale_factor

    @staticmethod
    def _summarize_ocr_result(result) -> dict:
        texts = []
        scores = []
        for item in result or []:
            if not item or len(item) < 3:
                continue
            text = item[1].strip()
            if not text:
                continue
            texts.append(text)
            scores.append(item[2])

        count = len(texts)
        avg_score = sum(scores) / count if count else 0.0
        return {"count": count, "avg_score": avg_score}

    @staticmethod
    def _needs_retry(stats: dict, retry_scale: float | None) -> bool:
        if retry_scale is None:
            return False
        if stats["count"] == 0:
            return True
        if stats["avg_score"] < _RETRY_CONFIDENCE_THRESHOLD:
            return True
        return False

    @staticmethod
    def _result_quality_score(stats: dict) -> float:
        if stats["count"] == 0:
            return float("-inf")
        return stats["avg_score"]

    @staticmethod
    def _box_area(box: tuple) -> float:
        return max(0.0, box[5]) * max(0.0, box[6])

    @staticmethod
    def _intersection_area(box_a: tuple, box_b: tuple) -> float:
        y_top = max(box_a[0], box_b[0])
        y_bottom = min(box_a[1], box_b[1])
        x_left = max(box_a[2], box_b[2])
        x_right = min(box_a[3], box_b[3])
        if y_bottom <= y_top or x_right <= x_left:
            return 0.0
        return (y_bottom - y_top) * (x_right - x_left)

    @classmethod
    def _is_duplicate_box(cls, box_a: tuple, box_b: tuple) -> bool:
        area_a = cls._box_area(box_a)
        area_b = cls._box_area(box_b)
        if area_a <= 0 or area_b <= 0:
            return False

        overlap = cls._intersection_area(box_a, box_b)
        if overlap <= 0:
            return False

        small_area = min(area_a, area_b)
        if overlap / small_area < _DEDUP_OVERLAP_THRESHOLD:
            return False

        width_a, width_b = max(1.0, box_a[6]), max(1.0, box_b[6])
        height_a, height_b = max(1.0, box_a[5]), max(1.0, box_b[5])
        width_ratio = max(width_a, width_b) / min(width_a, width_b)
        height_ratio = max(height_a, height_b) / min(height_a, height_b)

        if (
            width_ratio <= _DEDUP_SIMILAR_SIZE_RATIO
            and height_ratio <= _DEDUP_SIMILAR_SIZE_RATIO
        ):
            return True

        small_box = box_a if area_a <= area_b else box_b
        large_box = box_b if small_box is box_a else box_a
        small_width = max(1.0, small_box[6])
        small_height = max(1.0, small_box[5])
        large_width = max(1.0, large_box[6])
        small_aspect = small_width / small_height

        if (
            small_width / large_width <= _DEDUP_CHAR_WIDTH_RATIO
            and small_aspect <= _DEDUP_CHAR_ASPECT_RATIO
            and height_ratio <= _DEDUP_SIMILAR_SIZE_RATIO
        ):
            return True
        return False

    @classmethod
    def _dedupe_boxes(cls, boxes: list[tuple]) -> list[tuple]:
        ranked = sorted(
            boxes,
            key=lambda b: (-b[7], -(b[5] * b[6]), b[0], b[2]),
        )
        kept = []
        dropped = 0
        for box in ranked:
            if any(cls._is_duplicate_box(box, kept_box) for kept_box in kept):
                dropped += 1
                continue
            kept.append(box)
        if dropped:
            logger.debug("OCR 几何去重: %d -> %d", len(boxes), len(kept))
        return kept

    def recognize_image(self, img: Image.Image, include_regions: bool = False) -> dict:
        """接收 PIL Image 进行 OCR 识别，可同时返回归一化的文字区域。

        先用中文/英文模型识别，再按文字特征路由：
        - 结果含假名：按日语处理，交给日语模型；
        - 置信度高且含 CJK 字符：按中文处理，直接返回；
        - 置信度低：可能是韩文（中文模型会把谚文认成汉字），先试韩语模型；
        - 不含 CJK：可能是越南语，尝试越南语模型。
        只有对应识别结果出现目标文字特征时才替换，否则保留原结果。
        """
        result = self._recognize_with_engine(self._ensure_engine(), img, include_regions)
        text = result.get("text", "")
        if text and not any(char.isalpha() for char in text):
            return result

        # Kana is a strong Japanese signal even when the Chinese model reports
        # high confidence on the kanji it did recognize.
        if contains_kana(text):
            japanese = self._recognize_japanese(img, include_regions)
            if japanese is not None:
                return japanese
            return result

        confident = float(result.get("avg_score") or 0.0) >= _CONFIDENT_OCR_SCORE

        if confident and contains_cjk(text):
            return result

        if not confident or not text:
            korean = self._recognize_korean(img, include_regions)
            if korean is not None:
                return korean
            japanese = self._recognize_japanese(img, include_regions)
            if japanese is not None:
                return japanese

        if contains_cjk(text):
            return result

        vietnamese = self._recognize_vietnamese(img, include_regions)
        if vietnamese is not None:
            return vietnamese
        return result

    def _recognize_korean(self, img: Image.Image, include_regions: bool):
        engine = self._ensure_ko_engine()
        if engine is None:
            return None
        try:
            result = self._recognize_with_engine(
                engine,
                img,
                include_regions,
                keep_color=True,
            )
        except Exception:
            logger.exception("韩语 OCR 识别失败，回退中文/英文结果")
            return None
        if not contains_hangul(result.get("text", "")):
            return None
        if float(result.get("avg_score") or 0.0) < _KOREAN_MIN_SCORE:
            return None
        self._apply_nfc_normalization(result)
        logger.info("OCR 采用韩语识别结果")
        return result

    def _recognize_japanese(self, img: Image.Image, include_regions: bool):
        engine = self._ensure_ja_engine()
        if engine is None:
            return None
        try:
            result = self._recognize_with_engine(
                engine,
                img,
                include_regions,
                keep_color=True,
            )
        except Exception:
            logger.exception("日语 OCR 识别失败，回退中文/英文结果")
            return None
        if not contains_kana(result.get("text", "")):
            return None
        if float(result.get("avg_score") or 0.0) < _JAPANESE_MIN_SCORE:
            return None
        self._apply_nfc_normalization(result)
        logger.info("OCR 采用日语识别结果")
        return result

    def _recognize_vietnamese(self, img: Image.Image, include_regions: bool):
        engine = self._ensure_vi_engine()
        if engine is None:
            return None
        try:
            result = self._recognize_with_engine(
                engine,
                img,
                include_regions,
                keep_color=True,
            )
        except Exception:
            logger.exception("越南语 OCR 识别失败，回退中文/英文结果")
            return None
        if not looks_vietnamese(result.get("text", "")):
            return None
        self._apply_vietnamese_cleanup(result)
        logger.info("OCR 采用越南语识别结果")
        return result

    @staticmethod
    def _apply_nfc_normalization(result: dict) -> None:
        import unicodedata

        lines = [unicodedata.normalize("NFC", line) for line in result.get("lines", [])]
        result["lines"] = lines
        result["text"] = "\n".join(lines).strip()
        for region in result.get("regions", []):
            region["text"] = unicodedata.normalize("NFC", region.get("text", ""))

    @staticmethod
    def _apply_vietnamese_cleanup(result: dict) -> None:
        lines = [clean_vietnamese_text(line) for line in result.get("lines", [])]
        result["lines"] = lines
        result["text"] = "\n".join(lines).strip()
        for region in result.get("regions", []):
            region["text"] = clean_vietnamese_text(region.get("text", ""))

    def _recognize_with_engine(
        self,
        engine,
        img: Image.Image,
        include_regions: bool = False,
        keep_color: bool = False,
    ) -> dict:
        primary_img, primary_scale = self._preprocess_image(img, keep_color=keep_color)
        logger.info(
            "截图预处理完成(%dx%d, %.1fx)，开始 OCR 识别...",
            primary_img.size[0],
            primary_img.size[1],
            primary_scale,
        )

        primary_result, _ = self._run_engine(engine, primary_img)
        primary_stats = self._summarize_ocr_result(primary_result)

        merged = primary_result or []
        chosen_scale = primary_scale
        chosen_size = primary_img.size
        chosen_stats = primary_stats

        retry_scale = self._next_scale_factor(img.size, primary_scale)
        if self._needs_retry(primary_stats, retry_scale):
            retry_img, retry_scale = self._preprocess_image(
                img,
                scale_factor=retry_scale,
                keep_color=keep_color,
            )
            retry_result, _ = self._run_engine(engine, retry_img)
            retry_stats = self._summarize_ocr_result(retry_result)

            if self._result_quality_score(retry_stats) >= self._result_quality_score(primary_stats):
                merged = retry_result or []
                chosen_scale = retry_scale
                chosen_size = retry_img.size
                chosen_stats = retry_stats
                logger.info("OCR 回退启用: 采用 %.1fx 结果", retry_scale)
            else:
                logger.info("OCR 回退放弃: 保留 %.1fx 首轮结果", primary_scale)

        raw_boxes = []
        for item in merged:
            if not item or len(item) < 3:
                continue
            box, text, score = item[0], item[1], item[2]
            if score < 0.5 or not text.strip():
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            y_top = min(ys)
            y_bottom = max(ys)
            x_left = min(xs)
            x_right = max(xs)
            height = y_bottom - y_top
            width = x_right - x_left
            raw_boxes.append((y_top, y_bottom, x_left, x_right, text, height, width, score, box))

        result = {
            "text": "",
            "lines": [],
            "scale": chosen_scale,
            "avg_score": round(float(chosen_stats.get("avg_score") or 0.0), 6),
        }
        if include_regions:
            result["regions"] = []
            result["layout"] = "paragraph"
        if not raw_boxes:
            return result

        boxes = self._dedupe_boxes(raw_boxes)

        heights = sorted(b[5] for b in boxes)
        median_height = heights[len(heights) // 2]
        line_gap_threshold = median_height * 0.5

        lines = []
        boxes.sort(key=lambda b: (((b[0] + b[1]) / 2.0), b[2]))

        for b in boxes:
            b_y_center = (b[0] + b[1]) / 2.0
            placed = False
            for line in lines:
                line_centers = [(lb[0] + lb[1]) / 2.0 for lb in line]
                avg_center = sum(line_centers) / len(line_centers)
                if abs(b_y_center - avg_center) <= line_gap_threshold:
                    line.append(b)
                    placed = True
                    break
            if not placed:
                lines.append([b])

        lines.sort(key=lambda line: sum(lb[0] for lb in line) / len(line))

        output_lines = []
        for line in lines:
            line.sort(key=lambda b: b[2])
            texts = [b[4].strip() for b in line if b[4].strip()]
            output_lines.append(" ".join(texts))

        result["text"] = "\n".join(output_lines).strip()
        result["lines"] = output_lines
        if include_regions:
            width, height = chosen_size
            result["regions"] = [
                {
                    "text": box[4].strip(),
                    "points": [
                        [max(0.0, min(1.0, float(x) / width)), max(0.0, min(1.0, float(y) / height))]
                        for x, y in box[8]
                    ],
                }
                for line in lines
                for box in line
            ]
            result["layout"] = detect_layout(result["regions"])
        return result
