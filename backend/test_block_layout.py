from unittest import TestCase

from PIL import Image, ImageDraw

from backend.block_layout import find_block_layout


class BlockLayoutTests(TestCase):
    def test_two_nodes_do_not_mix_text_across_connector(self):
        width, height = 440, 220
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        for left in (20, 250):
            draw.rectangle((left, 40, left + 145, 155), fill=(230, 182, 182), outline="#4575a9", width=4)
        draw.line((165, 95, 250, 95), fill="red", width=4)
        regions = []
        definitions = (
            ("Power", 55, 66, 109, 83), ("Supply", 55, 97, 114, 115),
            ("Graphics", 275, 66, 344, 83), ("Processor", 275, 97, 352, 115),
            ("I2C", 190, 64, 223, 83),
        )
        for label, left, top, right, bottom in definitions:
            draw.text((left + 3, top + 3), label, fill="black")
            points = [(left, top), (right, top), (right, bottom), (left, bottom)]
            regions.append({"text": label, "points": [[x / width, y / height] for x, y in points]})
        labels, text = find_block_layout(image, regions)
        self.assertEqual([label["text"] for label in labels], ["Power Supply", "Graphics Processor"])
        self.assertIn("I2C", text)
        self.assertNotIn("Power Graphics", text)

    def test_protected_grid_is_not_treated_as_free_text(self):
        image = Image.new("RGB", (200, 120), "white")
        draw = ImageDraw.Draw(image)
        draw.text((44, 44), "Unsafe", fill="black")
        region = {"text": "Unsafe", "points": [[0.20, .30], [.51, .30], [.51, .55], [.20, .55]]}
        self.assertTrue(find_block_layout(image, [region])[0])
        self.assertEqual(find_block_layout(image, [region], (0.1, .2, .9, .7)), ([], ""))
