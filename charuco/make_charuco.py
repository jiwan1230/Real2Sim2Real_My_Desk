"""Make printable ChArUco boards as vector PDFs at exact physical size.

The layout is read from OpenCV's CharucoBoard (origin top-left, y down), so the
printed board matches cv2.aruco.CharucoDetector with the parameters in boards.json.

    python3 make_charuco.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
from reportlab.lib.pagesizes import A3, A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parent
DICT_NAME = "DICT_5X5_100"
PAGES = {"A4": landscape(A4), "A3": landscape(A3)}
TOP_MARGIN_MM = 12.0

# Separate id ranges so the two boards never get confused if both are in view.
BOARDS = [
    dict(name="charuco_A4_7x5_35mm", page="A4", squares=(7, 5), square_mm=35.0, marker_mm=26.0, first_id=0),
    dict(name="charuco_A3_11x7_35mm", page="A3", squares=(11, 7), square_mm=35.0, marker_mm=26.0, first_id=20),
]


def make_board(spec):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))
    nx, ny = spec["squares"]
    ids = np.arange(spec["first_id"], spec["first_id"] + nx * ny // 2, dtype=np.int32)
    board = cv2.aruco.CharucoBoard((nx, ny), spec["square_mm"], spec["marker_mm"], dictionary, ids)
    return dictionary, board


def board_origin_pt(spec):
    """Top-left corner of the board on the page, in PDF points (origin bottom-left)."""
    pw, ph = PAGES[spec["page"]]
    nx, _ = spec["squares"]
    return (pw - nx * spec["square_mm"] * mm) / 2, ph - TOP_MARGIN_MM * mm


def draw(spec):
    dictionary, board = make_board(spec)
    nx, ny = spec["squares"]
    s, m = spec["square_mm"], spec["marker_mm"]
    pw, ph = PAGES[spec["page"]]
    x0, top = board_origin_pt(spec)
    path = OUT / f"{spec['name']}.pdf"
    c = canvas.Canvas(str(path), pagesize=(pw, ph))
    c.setTitle(spec["name"])
    c.setFillColorRGB(0, 0, 0)
    c.setStrokeColorRGB(0, 0, 0)

    def box(x, y, w, h):  # board mm, origin top-left, y down
        c.rect(x0 + x * mm, top - (y + h) * mm, w * mm, h * mm, stroke=0, fill=1)

    bits = dictionary.markerSize
    cell = m / (bits + 2)
    marker_squares = set()
    for corners, marker_id in zip(board.getObjPoints(), board.getIds().ravel()):
        mx, my = np.asarray(corners)[:, :2].min(axis=0)
        marker_squares.add((int(my // s), int(mx // s)))
        black = cv2.aruco.generateImageMarker(dictionary, int(marker_id), bits + 2, borderBits=1) < 128
        for i, row in enumerate(black):
            j = 0
            while j < len(row):  # one rect per run of black cells, so no hairline seams
                if not row[j]:
                    j += 1
                    continue
                k = j
                while k < len(row) and row[k]:
                    k += 1
                box(mx + j * cell, my + i * cell, (k - j) * cell, cell)
                j = k

    # Markers sit in the white squares; every other square is black.
    for r in range(ny):
        for col in range(nx):
            if (r, col) not in marker_squares:
                box(col * s, r * s, s, s)

    # 100 mm bar to check the print scale.
    yb = top - ny * s * mm - 10 * mm
    c.setLineWidth(0.4)
    c.line(x0, yb, x0 + 100 * mm, yb)
    for t in range(11):
        c.line(x0 + t * 10 * mm, yb, x0 + t * 10 * mm, yb + (3 if t % 5 == 0 else 1.5) * mm)
    c.setFont("Helvetica", 8)
    c.drawString(x0 + 103 * mm, yb - 1, "100 mm: measure after printing")
    ids = board.getIds().ravel()
    c.drawString(x0, yb - 6 * mm,
                 f"ChArUco {nx}x{ny} squares | square {s:.1f} mm | marker {m:.1f} mm | {DICT_NAME} | "
                 f"ids {ids[0]}-{ids[-1]} | print at 100% (actual size), no fit-to-page")
    c.showPage()
    c.save()
    return path, ids


def main():
    meta = {"opencv": cv2.__version__, "dictionary": DICT_NAME, "legacy_pattern": False, "boards": []}
    for spec in BOARDS:
        path, ids = draw(spec)
        meta["boards"].append({**spec, "squares": list(spec["squares"]), "ids": ids.tolist(),
                               "pdf": path.name, "measured_square_mm": None})
        print(path)
    (OUT / "boards.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
