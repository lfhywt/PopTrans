"""Regression tests for conservative screenshot table overlays."""
from base64 import b64decode
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend import api_server
from backend.table_layout import find_table_labels


def table_image():
    image = Image.new("RGB", (360, 180), "white")
    draw = ImageDraw.Draw(image)
    for x in (10, 125, 240, 350):
        draw.line((x, 12, x, 160), fill="black", width=2)
    for y in (12, 54, 106, 160):
        draw.line((10, y, 350, y), fill="black", width=2)
    return image


def region(text, left, top, right, bottom):
    return {"text": text, "points": [[x / 360, y / 180] for x, y in
            [(left, top), (right, top), (right, bottom), (left, bottom)]]}


def table_regions():
    return [
        region("Parameter", 18, 25, 91, 41),
        region("Min.", 140, 25, 183, 41),
        region("Hz", 254, 25, 280, 41),
        region("Frame", 18, 64, 70, 77),
        region("rate", 18, 79, 56, 93),
        region("74.68", 142, 70, 201, 90),
        region("fCLK", 254, 70, 297, 90),
        region("tH(clk)", 254, 123, 313, 144),
        region("Text overlaps grid", 114, 123, 151, 145),
    ]


class TableOverlayTests(TestCase):
    def test_uses_labels_only_and_groups_multiline_cell(self):
        image = table_image()
        labels = find_table_labels(image, table_regions())
        self.assertEqual([label["text"] for label in labels], ["Parameter", "Min.", "Frame rate"])
        self.assertLess(labels[-1]["points"][2][0] * image.width, 125)

    def test_open_or_disconnected_boxes_are_not_a_grid(self):
        image = Image.new("RGB", (360, 180), "white")
        draw = ImageDraw.Draw(image)
        for x, y in [(10, 12), (125, 12), (10, 106), (125, 106)]:
            draw.rectangle((x, y, x + 90, y + 40), outline="black", width=2)
        self.assertEqual(find_table_labels(image, table_regions()), [])

    def test_api_keeps_original_raster_for_table(self):
        image = table_image()
        buf = BytesIO()
        image.save(buf, "PNG")
        ocr = {"text": "full text", "layout": "complex", "regions": table_regions()}
        with patch.object(api_server.ocr_engine, "recognize_image", return_value=ocr):
            result = TestClient(api_server.app).post(
                "/api/v1/ocr", data={"overlay": "true"},
                files={"file": ("table.png", buf.getvalue(), "image/png")},
            )
        self.assertEqual(result.status_code, 200)
        payload = result.json()
        self.assertEqual(payload["layout"], "table")
        self.assertEqual(payload["text"], "full text")
        self.assertEqual(len(payload["regions"]), 3)
        returned = Image.open(BytesIO(b64decode(payload["image_png"])))
        self.assertEqual(returned.tobytes(), image.tobytes())

    def test_prepare_failure_does_not_drop_text_or_return_500(self):
        buf = BytesIO()
        table_image().save(buf, "PNG")
        ocr = {"text": "full text", "layout": "complex", "regions": table_regions()}
        with patch.object(api_server.ocr_engine, "recognize_image", return_value=ocr), \
             patch.object(api_server, "table_overlay_plan", side_effect=RuntimeError("bad grid")):
            response = TestClient(api_server.app).post(
                "/api/v1/ocr", data={"overlay": "true"},
                files={"file": ("table.png", buf.getvalue(), "image/png")},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], "full text")
        self.assertEqual(response.json()["image_png"], "")
