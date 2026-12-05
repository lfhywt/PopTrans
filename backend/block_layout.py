"""Group OCR fragments in diagram nodes and fall back to isolated text labels."""
import math
import re

import cv2
import numpy as np

from backend.table_layout import _closed_cells, _text_boxes

_MAX_EDGE = 1800
_CJK = re.compile(r"[\u2e80-\u9fff]")
_SIGNAL = re.compile(r"(?:[A-Z][A-Z0-9+\-±/]{1,}|[a-z]{1,3}[A-Z][A-Za-z]*(?:\([A-Za-z]+\))?)")
_UNIT = re.compile(r"(?:Hz|kHz|MHz|GHz|ns|µs|μs|us|ms|s|clk|mA|mV|V|A|mm|cm|kg|dB)", re.I)


def _translate_label(text):
    if not any(char.isalpha() for char in text) or re.search(r"https?://|www\.|@", text, re.I):
        return False
    return not (_SIGNAL.fullmatch(text.strip("[]() ")) or _UNIT.fullmatch(text))


def _filled_rectangles(rgb):
    """Flat colored nodes may have interrupted outlines, but their fill is intact."""
    height, width = rgb.shape[:2]
    values = rgb.astype(np.int32) // 16
    colors = values[:, :, 0] * 256 + values[:, :, 1] * 16 + values[:, :, 2]
    histogram = np.bincount(colors.ravel(), minlength=4096)
    # Only common chromatic fills, not white paper, thin lines, or isolated glyphs.
    for key in np.argsort(histogram)[-12:][::-1]:
        if histogram[key] < 0.002 * width * height:
            break
        channels = (key // 256, key // 16 % 16, key % 16)
        if max(channels) - min(channels) < 2:
            continue
        mask = (colors == key).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for x, y, w, h, area in stats[1:]:
            if w >= 40 and h >= 24 and area >= 0.82 * w * h and w * h < 0.35 * width * height:
                yield int(x), int(y), int(x + w), int(y + h)


def _join_text(boxes):
    ordered = sorted(boxes, key=lambda box: ((box[1] + box[3]) / 2, box[0]))
    median_height = float(np.median([box[3] - box[1] for box in ordered]))
    rows = []
    for box in ordered:
        center = (box[1] + box[3]) / 2
        if not rows or center - rows[-1][0] > median_height * 0.55:
            rows.append((center, [box]))
        else:
            rows[-1][1].append(box)
    words = [box[4] for _, row in rows for box in sorted(row, key=lambda box: box[0])]
    result = words[0]
    for word in words[1:]:
        separator = "" if _CJK.fullmatch(result[-1]) and _CJK.fullmatch(word[0]) else " "
        result += separator + word
    return result


def _inside(box, rect, margin=0):
    x1, y1, x2, y2 = box[:4]
    left, top, right, bottom = rect
    return left + margin <= x1 and top + margin <= y1 and x2 <= right - margin and y2 <= bottom - margin


def _intersects(first, second):
    return min(first[2], second[2]) > max(first[0], second[0]) and min(first[3], second[3]) > max(first[1], second[1])


def _safe_patch(rgb, rect):
    left, top, right, bottom = rect
    patch = rgb[top:bottom, left:right].astype(np.int16)
    if patch.size == 0:
        return False
    edges = np.concatenate((patch[0], patch[-1], patch[:, 0], patch[:, -1]))
    fill = np.median(edges, axis=0)
    edge_difference = np.max(np.abs(edges - fill), axis=1)
    # Require actual glyphs and a mostly flat border. Edges with crossing arrows
    # aren't repaired; only this label is skipped, not the rest of the page.
    different = np.max(np.abs(patch - fill), axis=2) > 30
    return np.mean(edge_difference > 24) < 0.08 and 0.008 < np.mean(different) < 0.58


def _label(rgb, boxes, bounds, text):
    left = max(bounds[0], math.floor(min(box[0] for box in boxes)) - 2)
    top = max(bounds[1], math.floor(min(box[1] for box in boxes)) - 2)
    right = min(bounds[2], math.ceil(max(box[2] for box in boxes)) + 2)
    bottom = min(bounds[3], math.ceil(max(box[3] for box in boxes)) + 2)
    rect = (left, top, right, bottom)
    if right - left < 14 or bottom - top < 10 or not _safe_patch(rgb, rect):
        return None
    h, w = rgb.shape[:2]
    points = [[left/w, top/h], [right/w, top/h], [right/w, bottom/h], [left/w, bottom/h]]
    return rect, {"text": text, "points": points}


def find_block_layout(image, regions, excluded_bounds=None):
    """Return safe overlay labels and diagram-aware reading order.

    First group text in the smallest actual node. Unboxed OCR boxes may still
    be overlaid individually, but never join neighboring columns blindly.
    """
    w, h = image.size
    if not regions or min(w, h) < 20:
        return [], ""
    scale = min(1, _MAX_EDGE / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    rgb = np.asarray(image.convert("RGB").resize(size))
    boxes = _text_boxes(regions, *size)
    if excluded_bounds is not None:
        excluded = tuple(value * size[i % 2] for i, value in enumerate(excluded_bounds))
        boxes = [box for box in boxes if not _intersects(box, excluded)]
    if not boxes:
        return [], ""

    colored = list(_filled_rectangles(rgb))
    outlines = _closed_cells(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    rects = sorted(colored + outlines, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    # Never treat the enclosing area of an entire diagram as a text block.
    rects = [r for r in rects if (r[2] - r[0]) * (r[3] - r[1]) < 0.28 * size[0] * size[1]]
    taken = set()
    patches = []
    reading = []
    grouped = False

    def add_group(selected, bounds):
        selected_boxes = [boxes[i] for i in selected]
        text = _join_text(selected_boxes)
        reading.append((min(b[1] for b in selected_boxes), min(b[0] for b in selected_boxes), text))
        if not _translate_label(text):
            return
        candidate = _label(rgb, selected_boxes, bounds, text)
        if candidate is not None and not any(_intersects(candidate[0], previous[0]) for previous in patches):
            patches.append(candidate)

    for rect in rects:
        enclosed = [i for i, box in enumerate(boxes) if _inside(box, rect, 1)]
        if not enclosed or any(i in taken for i in enclosed):
            continue
        # Dense text inside an enclosing frame is not a node. Keep those OCR
        # boxes individual to avoid combining columns or masking other graphics.
        if len(enclosed) > 1:
            hits = [boxes[i] for i in enclosed]
            lines_span = max(b[3] for b in hits) - min(b[1] for b in hits)
            line_h = np.median([b[3] - b[1] for b in hits])
            if lines_span > max(4 * line_h, 0.60 * (rect[3] - rect[1])):
                continue
            grouped = True
        taken.update(enclosed)
        x1, y1, x2, y2 = rect
        add_group(enclosed, (x1 + 2, y1 + 2, x2 - 2, y2 - 2))

    for i, box in enumerate(boxes):
        if i not in taken:
            add_group([i], (1, 1, size[0] - 1, size[1] - 1))

    patches.sort(key=lambda item: (item[0][1], item[0][0]))
    text = "\n\n".join(line[2] for line in sorted(reading)) if grouped else ""
    return [label for _, label in patches], text