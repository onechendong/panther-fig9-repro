"""Digitize the paper's Fig. 12 stacked bars (images/fig12.png, 1583 x 348) into segment heights per bar.

usage: python digitize_fig12.py [IMAGE] [OUT.json] [--check CHECK.png]
Y calibration: least-squares fit of the 10 horizontal gridlines (0.0 - 4.5 step 0.5; gray 216 core, anti-aliased neighbours weighted by darkness). ~35.4 px per unit -> +-0.015 per half pixel.
Bars: columns whose plot-area pixels are mostly one of the 5 Excel segment colors; runs of such columns = one bar; heights read on the 3 central columns and averaged.
Each pixel goes to its nearest color among the 5 segments and white/grid; a pixel blended across a segment boundary goes to the nearer side (error <= 0.5 px per boundary).
Bars reaching the 4.5 axis top are clipped in the paper: flagged clipped, their top segment height is a lower bound.
Output: {"y_per_unit": .., "bars": [{"label": "MLP L1", "bar": "Base (digital)", "x": .., "clipped": bool, "segs": {"Other": .., "OPA": .., "MTVM": .., "MVM": .., "RW": ..}, "total": ..}]}
"""
import argparse, json
from PIL import Image

SIZE = (1583, 348)
SEG_COLORS = {"Other": (165, 165, 165), "OPA": (236, 125, 49), "MTVM": (112, 172, 70), "MVM": (255, 191, 0), "RW": (90, 154, 212)}
BACK = {"white": (255, 255, 255), "grid": (216, 216, 216)}
X0, X1 = 120, 1445          # plot area, left of the legend
Y_TOP, Y_BASE = 30, 197     # rows scanned for bars (above the 4.5 line to below the 0 line)
GRID_X = range(120, 1440)
MLP = [f"MLP L{i}" for i in (1, 2, 3, 4)]
VGG = [f"VGG L{i}" for i in (1, 2, 3, 4, 5, 7, 10, 11, 13, 14, 15, 16)]
LABELS = [(l, b) for l in MLP for b in ("Base (digital)", "Base (mvm)", "Our Design")] + \
         [(l, b) for l in VGG for b in ("Base (digital)", "Base (mvm)", "Base (opa/mvm)", "Our Design")]


def nearest(p):
    d = lambda c: sum((u - v) ** 2 for u, v in zip(p, c))
    return min(list(SEG_COLORS.items()) + list(BACK.items()), key=lambda kv: d(kv[1]))[0]


def calibrate(im):
    """gridline centres -> (y0 at value 0, px per unit), fitted on the 10 lines 0.0 - 4.5."""
    dark = []
    for y in range(Y_TOP - 10, Y_BASE + 3):
        row = [im.getpixel((x, y)) for x in GRID_X]
        gray = [255 - p[0] for p in row if abs(p[0] - p[1]) < 6 and abs(p[1] - p[2]) < 6 and 200 <= p[0] < 250]
        dark.append((y, sum(gray) if len(gray) > len(row) // 3 else 0))
    lines, cur = [], []
    for y, w in dark + [(None, 0)]:
        if w:
            cur.append((y, w))
        elif cur:
            lines.append(sum(y * w for y, w in cur) / sum(w for _, w in cur)), cur.clear()
    assert len(lines) == 10, f"expected 10 gridlines, found {len(lines)}: {lines}"
    vals = [4.5 - 0.5 * i for i in range(10)]
    n, mx, my = 10, sum(vals) / 10, sum(lines) / 10
    k = sum((v - mx) * (y - my) for v, y in zip(vals, lines)) / sum((v - mx) ** 2 for v in vals)
    resid = max(abs(my + k * (v - mx) - y) for v, y in zip(vals, lines))
    assert resid < 0.6, f"gridlines not evenly spaced (max residual {resid:.2f} px)"
    return my - k * mx, -k, resid


def main(path, out, check=None):
    im = Image.open(path).convert("RGB")
    assert im.size == SIZE, f"calibrated for {SIZE}, got {im.size}"
    y0, ppu, resid = calibrate(im)
    cls = {x: [nearest(im.getpixel((x, y))) for y in range(Y_TOP, Y_BASE)] for x in range(X0, X1)}
    is_bar = [x for x in range(X0, X1) if sum(c in SEG_COLORS for c in cls[x]) >= 4]
    runs, cur = [], [is_bar[0]]
    for x in is_bar[1:]:
        if x == cur[-1] + 1:
            cur.append(x)
        else:
            runs.append(cur)
            cur = [x]
    runs.append(cur)
    runs = [r for r in runs if len(r) >= 5]  # drop stray columns (axis ticks, text)
    assert len(runs) == len(LABELS), f"expected {len(LABELS)} bars, found {len(runs)}"
    y_axis_top = y0 - 4.5 * ppu
    bars = []
    for (label, bar), r in zip(LABELS, runs):
        mid = r[len(r) // 2 - 1:len(r) // 2 + 2]
        segs = {s: sum(cls[x].count(s) for x in mid) / len(mid) / ppu for s in SEG_COLORS}
        top = min(Y_TOP + i for x in mid for i, c in enumerate(cls[x]) if c in SEG_COLORS)
        bars.append(dict(label=label, bar=bar, x=(r[0] + r[-1]) / 2, clipped=top <= y_axis_top + 1.5,
                         segs={k: round(v, 3) for k, v in segs.items()}, total=round(sum(segs.values()), 3)))
    json.dump(dict(image=path, y0=y0, y_per_unit=ppu, grid_residual_px=resid, bars=bars), open(out, "w"), indent=1)
    print(f"y0 {y0:.2f} px, {ppu:.2f} px/unit (grid residual {resid:.2f} px); {len(bars)} bars -> {out}")
    if check:  # redraw the read segment boundaries on the image
        from PIL import ImageDraw
        c = im.copy()
        dr = ImageDraw.Draw(c)
        for b in bars:
            y = y0
            for s in SEG_COLORS:
                y -= b["segs"][s] * ppu
                dr.line([(b["x"] - 6, y), (b["x"] + 6, y)], fill=(0, 0, 0))
        c.save(check)
        print(f"check image {check}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", default="images/fig12.png")
    ap.add_argument("out", nargs="?", default="data/fig11/paper_fig12_digitized.json")
    ap.add_argument("--check")
    a = ap.parse_args()
    main(a.image, a.out, a.check)
