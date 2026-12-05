import unittest

from PIL import Image

from backend.ocr_service import (
    OCRService,
    clean_vietnamese_text,
    contains_cjk,
    contains_hangul,
    contains_kana,
    detect_layout,
    looks_vietnamese,
)


class _FakeEngine:
    """Return canned OCR lines for any image, in RapidOCR's result shape."""

    def __init__(self, lines, score=0.99):
        self.lines = lines
        self.score = score
        self.calls = 0

    def __call__(self, img):
        self.calls += 1
        box = [[0, 0], [30, 0], [30, 12], [0, 12]]
        return [[box, line, self.score] for line in self.lines], None


class _ForbiddenEngine:
    def __init__(self, name="recognition"):
        self.name = name

    def __call__(self, img):
        raise AssertionError(f"{self.name} engine should not be used here")


class OCRTextHelpersTest(unittest.TestCase):
    def test_contains_cjk_detects_han_kana_and_hangul(self):
        self.assertTrue(contains_cjk("你好世界"))
        self.assertTrue(contains_cjk("こんにちは"))
        self.assertTrue(contains_cjk("안녕하세요"))
        self.assertFalse(contains_cjk("Hello world"))

    def test_contains_hangul_detects_syllables_and_jamo(self):
        self.assertTrue(contains_hangul("마음이 괴로울 때가 있다"))
        self.assertTrue(contains_hangul("한"))
        self.assertFalse(contains_hangul("你好世界"))
        self.assertFalse(contains_hangul("Hello"))

    def test_contains_kana_detects_hiragana_and_katakana(self):
        self.assertTrue(contains_kana("わたしの趣味"))
        self.assertTrue(contains_kana("カタカナ"))
        self.assertFalse(contains_kana("你好世界"))
        self.assertFalse(contains_kana("한국어"))
        self.assertFalse(contains_kana("Hello"))

    def test_looks_vietnamese_requires_vietnamese_specific_letters(self):
        self.assertTrue(looks_vietnamese("Hội An"))
        self.assertTrue(looks_vietnamese("Đà Nẵng"))
        self.assertTrue(looks_vietnamese("Tiếng Việt"))
        self.assertFalse(looks_vietnamese("Hello world"))
        self.assertFalse(looks_vietnamese("Café à Paris"))
        self.assertFalse(looks_vietnamese("你好"))

    def test_clean_vietnamese_text_repairs_l_i_confusion(self):
        self.assertEqual(clean_vietnamese_text("Ià kỷ niệm"), "là kỷ niệm")
        self.assertEqual(clean_vietnamese_text("người Iàng"), "người làng")
        self.assertEqual(clean_vietnamese_text("nó Ilà"), "nó là")
        self.assertEqual(clean_vietnamese_text("chiêc áo Iụa"), "chiêc áo lụa")
        # Real words starting with In/It must be preserved.
        self.assertEqual(clean_vietnamese_text("In ấn"), "In ấn")
        self.assertEqual(clean_vietnamese_text("It ra"), "It ra")


class LayoutDetectionTest(unittest.TestCase):
    @staticmethod
    def _region(left, top, width, height):
        return {
            "text": "x",
            "points": [
                [left, top],
                [left + width, top],
                [left + width, top + height],
                [left, top + height],
            ],
        }

    def test_empty_layout_is_paragraph(self):
        self.assertEqual(detect_layout([]), "paragraph")

    def test_single_column_paragraph(self):
        regions = [self._region(0.1, 0.1 + i * 0.08, 0.8, 0.06) for i in range(5)]
        self.assertEqual(detect_layout(regions), "paragraph")

    def test_many_cell_table_is_complex(self):
        regions = [
            self._region(0.05 + col * 0.15, 0.05 + row * 0.1, 0.12, 0.05)
            for row in range(8)
            for col in range(6)
        ]
        self.assertEqual(detect_layout(regions), "complex")

    def test_slide_columns_are_complex(self):
        regions = [
            self._region(0.05, 0.1 + row * 0.2, 0.1, 0.05) for row in range(3)
        ] + [self._region(0.8, 0.1 + row * 0.2, 0.1, 0.05) for row in range(3)]
        self.assertEqual(detect_layout(regions), "complex")

    def test_small_form_with_large_gaps_is_complex(self):
        regions = [
            self._region(0.05, 0.1 + row * 0.15, 0.15, 0.05) for row in range(4)
        ] + [self._region(0.7, 0.1 + row * 0.15, 0.15, 0.05) for row in range(4)]
        self.assertEqual(detect_layout(regions), "complex")

    def test_two_line_paragraph_stays_simple(self):
        regions = [
            self._region(0.1, 0.2, 0.8, 0.08),
            self._region(0.1, 0.35, 0.5, 0.08),
        ]
        self.assertEqual(detect_layout(regions), "paragraph")


class OCRLanguageRoutingTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (64, 64), color=(255, 255, 255))

    def _service(
        self,
        chinese_lines,
        vietnamese_lines=None,
        korean_lines=None,
        japanese_lines=None,
        chinese_score=0.99,
        korean_score=0.99,
        japanese_score=0.99,
    ):
        service = OCRService()
        service._engine = _FakeEngine(chinese_lines, chinese_score)
        service._vi_checked = True
        service._vi_engine = (
            _FakeEngine(vietnamese_lines) if vietnamese_lines is not None else None
        )
        service._ko_checked = True
        service._ko_engine = (
            _FakeEngine(korean_lines, korean_score) if korean_lines is not None else None
        )
        service._ja_checked = True
        service._ja_engine = (
            _FakeEngine(japanese_lines, japanese_score)
            if japanese_lines is not None
            else None
        )
        return service

    def test_chinese_result_does_not_run_other_engines(self):
        service = self._service(["你好世界"])
        service._vi_engine = _ForbiddenEngine("Vietnamese")
        service._ko_engine = _ForbiddenEngine("Korean")
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "你好世界")

    def test_numeric_text_does_not_run_other_engines(self):
        service = self._service(["12345"])
        service._vi_engine = _ForbiddenEngine("Vietnamese")
        service._ko_engine = _ForbiddenEngine("Korean")
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "12345")

    def test_empty_chinese_result_still_tries_vietnamese(self):
        service = self._service([], ["Hội An"])
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "Hội An")

    def test_vietnamese_result_is_preferred_for_latin_text(self):
        service = self._service(["Chiec ao dai"], ["Chiếc áo dài Ià kỷ niệm"])
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "Chiếc áo dài là kỷ niệm")

    def test_english_text_keeps_chinese_engine_result(self):
        service = self._service(["Hello world"], ["Hello world"])
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "Hello world")

    def test_missing_vietnamese_model_keeps_original_result(self):
        service = self._service(["Chiec ao dai"], None)
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "Chiec ao dai")

    def test_vietnamese_regions_are_cleaned_too(self):
        service = self._service(["Chiec"], ["Ià Hội An"])
        result = service.recognize_image(self.image, include_regions=True)
        self.assertEqual(result["regions"][0]["text"], "là Hội An")

    def test_low_confidence_korean_garbage_prefers_korean_model(self):
        service = self._service(
            ["2卫号号叫,L卡0"],
            korean_lines=["마음이 괴로울 때가 있다."],
            chinese_score=0.75,
        )
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "마음이 괴로울 때가 있다.")

    def test_confident_chinese_skips_korean_engine(self):
        service = self._service(["你好世界"], korean_lines=["안녕하세요"])
        service._ko_engine = _ForbiddenEngine("Korean")
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "你好世界")

    def test_low_confidence_chinese_without_hangul_keeps_result(self):
        service = self._service(
            ["你好世界"],
            korean_lines=["not hangul"],
            chinese_score=0.7,
        )
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "你好世界")

    def test_low_confidence_chinese_runs_korean_before_vietnamese(self):
        service = self._service(
            ["2卫号号叫,L卡0"],
            vietnamese_lines=["Hội An"],
            korean_lines=["마음이 괴로울 때가 있다."],
            chinese_score=0.75,
        )
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "마음이 괴로울 때가 있다.")

    def test_low_scoring_korean_result_is_rejected(self):
        service = self._service(
            ["2卫号号叫,L卡0"],
            korean_lines=["마음이 괴로울 때가 있다."],
            chinese_score=0.75,
            korean_score=0.5,
        )
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "2卫号号叫,L卡0")

    def test_korean_syllables_are_nfc_normalized(self):
        # Decomposed Jamo should become precomposed Hangul syllables.
        service = self._service(
            ["2卫号号叫,L卡0"],
            korean_lines=["\u1112\u1161\u11ab"],
            chinese_score=0.75,
        )
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "한")

    def test_kana_result_prefers_japanese_model_even_when_confident(self):
        service = self._service(
            ["の趣味。、一番好事写真。"],
            japanese_lines=["わたしの趣味はたくさんあります。"],
            chinese_score=0.95,
        )
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "わたしの趣味はたくさんあります。")

    def test_japanese_result_without_kana_is_rejected(self):
        service = self._service(
            ["の"],
            japanese_lines=["漢字"],
            chinese_score=0.95,
        )
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "の")

    def test_low_scoring_japanese_result_is_rejected(self):
        service = self._service(
            ["の"],
            japanese_lines=["わたしの趣味"],
            chinese_score=0.95,
            japanese_score=0.5,
        )
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "の")

    def test_low_confidence_all_kanji_tries_japanese_after_korean(self):
        service = self._service(
            ["漢字"],
            korean_lines=["not hangul"],
            japanese_lines=["これは漢字です"],
            chinese_score=0.7,
        )
        result = service.recognize_image(self.image)
        self.assertEqual(result["text"], "これは漢字です")


if __name__ == "__main__":
    unittest.main()
