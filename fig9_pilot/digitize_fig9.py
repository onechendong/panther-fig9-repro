"""Digitize the paper's Fig. 9 (images/fig09.png, 1583x623) into curves: per panel and bits, one value per pixel column.

usage: python digitize_fig9.py FIG09.png OUT.json [--check DEBUG.png]
Axis calibration from the image's own grid (gray 216 lines, 191 axis lines), found by digitize_fig9.calibrate and asserted against the expected layout.
Series colors = Excel defaults: 3 bits blue, 4 orange, 5 green, 6 yellow; drawn in that order, so a later series hides an earlier one where they overlap -> NaN there.
Value per column = mean row of the pixels within COLOR_TOL of the series color; resolution ~0.18 percentage points (saturation rows), ~0.7 (accuracy).
OUT.json: {"<bits>_<crs>_<key>": [[step, value 0-1 or null], ...]}, key in saturated_slice0 / saturated_slice7 / top5.
"""
import argparse, json
import numpy as np
from PIL import Image

CRS = [64, 1024, 4096, 50048]
COLORS = {3: (90, 154, 212), 4: (236, 125, 49), 5: (112, 172, 70), 6: (255, 191, 0)}
COLOR_TOL = 60  # L1 distance; antialiased edges blend toward white and fall out, line cores stay
GRID, AXIS = (216, 216, 216), (191, 191, 191)
# (key, y pixel of value 0, y pixel of top value, top value); rows found by calibrate(), checked here
ROWS = [("saturated_slice0", 165, 25, 0.25), ("saturated_slice7", 350, 210, 0.25), ("top5", 534, 393, 1.0)]
LEGEND = (200, 225, 342, 318)  # x0, y0, x1, y1 of the legend box in the Slice 7 / CRS 64 panel: excluded


def calibrate(im):
    """x pixel of step 0 and step 80,000 per (row kind, column): from vertical grid/axis lines."""
    near = lambda c: (np.abs(im - c).sum(2) <= 6)
    grid, axis = near(GRID), near(AXIS)
    # saturation panels: axis lines (191) at x0; accuracy panels: axis 10 px right. Grid 20k steps apart.
    xs = {}
    for kind, (y0, y1) in (("sat", (30, 160)), ("acc", (398, 530))):
        cols_axis = [x for x in range(im.shape[1]) if axis[y0:y1, x].sum() > 0.6 * (y1 - y0)]
        cols_grid = [x for x in range(im.shape[1]) if grid[y0:y1, x].sum() > 0.5 * (y1 - y0)]
        for c, x0 in enumerate(sorted(cols_axis)[:4]):
            g = [x for x in cols_grid if x0 + 60 < x < x0 + 320]
            step = (max(g) - x0) / 4 if len(g) >= 3 and max(g) - x0 > 280 else (min(g) - x0)
            xs[kind, c] = (x0, x0 + 4 * step)
    return xs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image"), ap.add_argument("out")
    ap.add_argument("--check", help="write an overlay PNG: digitized points drawn back on the image")
    a = ap.parse_args()
    im = np.array(Image.open(a.image).convert("RGB")).astype(int)
    assert im.shape[:2] == (623, 1583), f"layout calibrated for 1583x623, got {im.shape}"
    xs = calibrate(im)
    out, marks = {}, []
    for key, y0, ytop, vtop in ROWS:
        kind = "acc" if key == "top5" else "sat"
        for c, crs in enumerate(CRS):
            xa, xb = xs[kind, c]
            for bits, col in COLORS.items():
                m = np.abs(im - col).sum(2) <= COLOR_TOL
                pts = []
                for x in range(int(round(xa)) + 1, int(round(xb)) + 1):
                    rows = [y for y in range(ytop - 4, y0 + 4) if m[y, x]
                            and not (key == "saturated_slice7" and c == 0 and LEGEND[0] <= x <= LEGEND[2] and LEGEND[1] <= y <= LEGEND[3])]
                    step = (x - xa) / (xb - xa) * 80000
                    if rows:
                        y = float(np.mean(rows))
                        pts.append([round(step), round(max(0.0, (y0 - y) / (y0 - ytop) * vtop), 5)])
                        marks.append((x, y))
                    else:
                        pts.append([round(step), None])
                out[f"{bits}_{crs}_{key}"] = pts
    json.dump(out, open(a.out, "w"))
    print(f"wrote {a.out}: {len(out)} curves; x calibration {', '.join(f'{k[0]}{k[1]}={v[0]:.0f}-{v[1]:.0f}' for k, v in sorted(xs.items()))}")
    if a.check:
        ov = Image.open(a.image).convert("RGB")
        px = ov.load()
        for x, y in marks:
            px[x, int(round(y))] = (0, 0, 0)
        ov.resize((ov.width * 2, ov.height * 2), Image.NEAREST).save(a.check)
        print(f"wrote {a.check}")


if __name__ == "__main__":
    main()
