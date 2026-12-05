"""Copy the OCR models into the Windows release directory."""

from pathlib import Path
from shutil import copy2

import rapidocr_onnxruntime


def main():
    root = Path(__file__).resolve().parents[1]
    package_models = Path(rapidocr_onnxruntime.__file__).resolve().parent / "models"
    asset_models = root / "assets" / "ocr"
    release_models = root / "dist-go" / "models" / "rapidocr"
    files = (
        package_models / "ch_PP-OCRv4_det_infer.onnx",
        package_models / "ch_PP-OCRv4_rec_infer.onnx",
        package_models / "ch_ppocr_mobile_v2.0_cls_infer.onnx",
        asset_models / "vi_PP-OCRv6_rec_infer.onnx",
        asset_models / "vi_PP-OCRv6_rec_dict.txt",
        asset_models / "VI-PP-OCRv6-LICENSE.txt",
        asset_models / "korean_PP-OCRv5_rec_infer.onnx",
        asset_models / "KO-PP-OCRv5-LICENSE.txt",
        asset_models / "japan_PP-OCRv6_rec_small.onnx",
        asset_models / "JA-PP-OCRv6-LICENSE.txt",
    )

    release_models.mkdir(parents=True, exist_ok=True)
    for source in files:
        copy2(source, release_models / source.name)


if __name__ == "__main__":
    main()
