"""Find closed table cells that can be covered without changing grid lines."""
import math
import re

import cv2
import numpy as np

# Work on a bounded image so screenshots on 4K monitors stay cheap.
_MAX_EDGE = 1800
_MIN_CELLS = 4
_NOT_A_LABEL = re.compile(r"(?:https?://|www\.|@)", re.I)
_UNITS = {"hz", "khz", "mhz", "ghz", "s", "ms", "us", "μs", "µs", "ns",
          "v", "mv", "a", "ma", "ua", "μa", "clk", "px", "mm", "cm", "db"}


def _can_translate(text):
    if not text or len(text) > 120 or _NOT_A_LABEL.search(text):
        return False
    if text.lower() in _UNITS or "_" in text or re.fullmatch(r"[a-z]{1,3}[A-Z]+[A-Za-z]*(?:\([A-Za-z]+\))?", text):
        return False
    # Treat short identifiers (fCLK, tHPW, VDD, etc.) as data, not labels.
    # Keep pure measurements untouched. A descriptive label with numbers can
    # be rendered only if those numbers and units survive the translation.
    if any(character.isdigit() for character in text):
        if re.fullmatch(r"[-+±~<>]?\s*\d[\d.,~ ±/+-]*(?:\s*[A-Za-zµμ%°]+)?", text):
            return False
        if not re.search(r"[A-Za-z]{3,}|[\u2e80-\u9fff]", text):
            return False
    token = text.strip("[]()")
    if token.isascii() and token.isalnum() and len(token) <= 5:
        if not (token.islower() or token.istitle()):
            return False
    return any(character.isalpha() for character in text)


def _closed_cells(gray):
    height, width = gray.shape
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Long horizontal/vertical strokes survive; ordinary glyphs do not.
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                                  np.ones((1, max(18, width // 35)), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                                np.ones((max(12, height // 60), 1), np.uint8))
    grid = horizontal | vertical
    _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(grid), connectivity=4)
    cells = []
    for left, top, cell_w, cell_h, area in stats[1:]:
        right, bottom = left + cell_w, top + cell_h
        if (left < 1 or top < 1 or right >= width or bottom >= height
                or cell_w < 20 or cell_h < 11 or area < 0.94 * cell_w * cell_h):
            continue
        if (np.mean(horizontal[top - 1, left:right] != 0) >= 0.8
                and np.mean(horizontal[bottom, left:right] != 0) >= 0.8
                and np.mean(vertical[top:bottom, left - 1] != 0) >= 0.8
                and np.mean(vertical[top:bottom, right] != 0) >= 0.8):
            cells.append((int(left), int(top), int(right), int(bottom)))
    return cells


def _main_grid(cells):
    """Use the largest set of cells sharing both vertical and horizontal edges."""
    if not _MIN_CELLS <= len(cells) <= 400:
        return []
    links = [[] for _ in cells]
    for i, (left, top, right, bottom) in enumerate(cells):
        for j in range(i + 1, len(cells)):
            x1, y1, x2, y2 = cells[j]
            across = (min(abs(right - x1), abs(x2 - left)) <= 5
                      and min(bottom, y2) - max(top, y1) >= 8)
            down = (min(abs(bottom - y1), abs(y2 - top)) <= 5
                    and min(right, x2) - max(left, x1) >= 14)
            if across or down:
                links[i].append((j, across, down))
                links[j].append((i, across, down))

    visited = set()
    best = []
    for start in range(len(cells)):
        if start in visited:
            continue
        stack = [start]
        component = []
        has_rows = has_columns = False
        while stack:
            index = stack.pop()
            if index in visited:
                continue
            visited.add(index)
            component.append(cells[index])
            for neighbor, across, down in links[index]:
                has_columns |= across
                has_rows |= down
                if neighbor not in visited:
                    stack.append(neighbor)
        if has_rows and has_columns and len(component) > len(best):
            best = component
    return best if len(best) >= _MIN_CELLS else []


def _assign_text_to_cells(cells, boxes):
    """OCR boxes can have a few pixels of padding beyond actual glyphs."""
    assigned = [[] for _ in cells]
    uncertain = set()
    for box in boxes:
        x1, y1, x2, y2, _ = box
        area = (x2 - x1) * (y2 - y1)
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        overlaps = []
        for index, (left, top, right, bottom) in enumerate(cells):
            overlap = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
            if overlap:
                overlaps.append((overlap / area, index))

        overlaps.sort(reverse=True)
        if not overlaps:
            continue
        best, index = overlaps[0]
        second = overlaps[1][0] if len(overlaps) > 1 else 0
        left, top, right, bottom = cells[index]
        if best >= 0.60 and second <= 0.27 and left < center_x < right and top < center_y < bottom:
            assigned[index].append(box)
        else:
            uncertain.update(index for fraction, index in overlaps if fraction > 0.27)
    return assigned, uncertain


def _text_boxes(regions, width, height):
    boxes = []
    for region in regions:
        text = str(region.get("text") or "").strip()
        try:
            xy = [(float(x) * width, float(y) * height) for x, y in region["points"]]
        except (KeyError, TypeError, ValueError):
            continue
        if not xy or not all(math.isfinite(n) for point in xy for n in point):
            continue
        xs, ys = zip(*xy)
        left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
        if text and right > left and bottom > top:
            boxes.append((left, top, right, bottom, text))
    return boxes


def table_overlay_plan(image, regions):
    """Return non-overlapping label regions in reliably enclosed table cells.

    Geometry remains in the existing normalized OCR format; no transport changes.
    Each rectangle is restricted to the ink area plus a small, grid-safe margin.
    """
    width, height = image.size
    if len(regions) < 4 or min(width, height) < 80:
        return [], None
    scale = min(1, _MAX_EDGE / max(width, height))
    size = (round(width * scale), round(height * scale))
    gray = np.asarray(image.convert("L").resize(size))
    cells = sorted(_main_grid(_closed_cells(gray)), key=lambda cell: (cell[1], cell[0]))
    if not cells:
        return [], None
    assigned, uncertain = _assign_text_to_cells(cells, _text_boxes(regions, *size))
    labels = []
    for index, (left, top, right, bottom) in enumerate(cells):
        hits = assigned[index]
        if index in uncertain or not hits:
            continue
        height_hint = min(y2 - y1 for _, y1, _, y2, _ in hits)
        hits.sort(key=lambda b: (round((b[1] - top) / max(3, height_hint * 0.6)), b[0]))
        text = " ".join(box[4] for box in hits)
        if not _can_translate(text):
            continue
        x1 = max(left + 1, math.floor(min(b[0] for b in hits)) - 2) / size[0]
        y1 = max(top + 1, math.floor(min(b[1] for b in hits)) - 2) / size[1]
        x2 = min(right - 1, math.ceil(max(b[2] for b in hits)) + 2) / size[0]
        y2 = min(bottom - 1, math.ceil(max(b[3] for b in hits)) + 2) / size[1]
        labels.append({"text": text, "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]})
    bounds = (
        min(cell[0] for cell in cells) / size[0],
        min(cell[1] for cell in cells) / size[1],
        max(cell[2] for cell in cells) / size[0],
        max(cell[3] for cell in cells) / size[1],
    )
    return labels, bounds


def find_table_labels(image, regions):
    return table_overlay_plan(image, regions)[0]
