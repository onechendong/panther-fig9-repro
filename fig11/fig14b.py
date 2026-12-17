"""Fig. 14(b): energy-efficiency ratio of Variant #2 over Variant #3 vs batch size, from the paper image and from our constants.

usage: python fig14b.py [OUT.png] [--image images/fig14.png] [--bars data/fig11/bars_dynamic.json] [--root data/fig11/sim]
Model: both variants run the same MVM / MTVM / OPA per example; Variant #3 adds one commit per batch (serial read of the third crossbar copy + write into the
two working copies). On the weight-update path: ratio(B) = (B x OPA + commit) / (B x OPA) = 1 + c / B, c = commit / OPA per example, both per 128x128 block.
Paper: the curve is digitized (blue line, y calibrated on the log2 gridlines 1 - 64) and c is fitted (log least squares).
Ours: OPA per example per block from the simulator (panther, mL3), commit = k x the read/write constant fitted to Fig. 12 (recompute.py), k = 1 (one read + write)
and k = 2 (writes into two copies, read neglected) -- both inferred, the paper does not give the commit cost.
"""
import argparse, json, math, os, sys
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recompute import load, quantities, NETS, XBAR

SIZE = (780, 285)
B = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
GRID = [(33.0, 64), (56.0, 32), (80.0, 16), (103.0, 8), (127.0, 4), (150.0, 2), (173.5, 1)]  # right panel gridline rows (px) -> value
X_FIRST, X_LAST = 481, 751  # blue line ends = B-64 and B-8192 category centres


def digitize(path):
    im = Image.open(path).convert("RGB")
    assert im.size == SIZE, f"calibrated for {SIZE}, got {im.size}"
    blue = lambda p: p[2] > 180 and p[0] < 140 and p[1] < 190
    xs, ys = [math.log2(v) for _, v in GRID], [y for y, _ in GRID]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    k = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    resid = max(abs(my + k * (x - mx) - y) for x, y in zip(xs, ys))
    assert resid < 0.6, f"gridlines off the log2 scale by {resid:.2f} px"
    out = []
    for i, b in enumerate(B):
        x = round(X_FIRST + (X_LAST - X_FIRST) * i / (len(B) - 1))
        cols = [x, x + 1, x + 2] if i == 0 else [x - 2, x - 1, x] if i == len(B) - 1 else [x - 1, x, x + 1]  # stay on the line at its ends
        yv = [y for c in cols for y in range(im.size[1]) if blue(im.getpixel((c, y)))]
        out.append(2 ** ((sum(yv) / len(yv) - my) / k + mx))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default="images/fig14b_repro.png")
    ap.add_argument("--image", default="images/fig14.png")
    ap.add_argument("--bars", default="data/fig11/bars_dynamic.json")
    ap.add_argument("--root", default="data/fig11/sim")
    a = ap.parse_args()
    paper = digitize(a.image)
    c_paper = math.exp(sum(math.log((r - 1) * b) for r, b in zip(paper, B)) / len(B))
    print("paper (digitized): " + "  ".join(f"B-{b} {r:.2f} (c {(r - 1) * b:.0f})" for b, r in zip(B, paper)))
    print(f"paper: fitted c = {c_paper:.0f}; 1 + c/B: " + " ".join(f"{1 + c_paper / b:.2f}" for b in B))
    c, m, e = load(os.path.join(a.root, "mL3-panther"))
    blocks = sum(math.ceil(i / XBAR) * math.ceil(o / XBAR) for i, o in NETS["mL3"][1])
    opa = quantities(c, m, e, leak=False)["OPA"] / blocks
    rw = json.load(open(a.bars))["rw_per_block_J"]
    ours = {kk: kk * rw / opa for kk in (1, 2)}
    print(f"ours: OPA per example per block {opa * 1e9:.2f} nJ, read/write per block (Fig. 12 fit) {rw * 1e9:.0f} nJ -> c = {ours[1]:.0f} (k=1), {ours[2]:.0f} (k=2); paper / ours = {c_paper / ours[1]:.1f}, {c_paper / ours[2]:.1f}")

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    xs = range(len(B))
    ax.plot(xs, paper, color="#191919", lw=0, marker="o", ms=8, label="paper Fig. 14(b) (digitized)", zorder=3)
    ax.plot(xs, [1 + c_paper / b for b in B], color="#257de0", lw=2, label=f"1 + c/B, c = {c_paper:,.0f} fitted to paper")
    ax.plot(xs, [1 + ours[2] / b for b in B], color="#f47230", lw=2, label=f"ours, commit = 2 writes (c = {ours[2]:.0f}, inferred)")
    ax.plot(xs, [1 + ours[1] / b for b in B], color="#00b894", lw=2, label=f"ours, commit = 1 read + write (c = {ours[1]:.0f}, inferred)")
    ax.set_yscale("log", base=2)
    ax.set_yticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
    ax.set_xticks(list(xs), [f"B-{b}" for b in B], rotation=45)
    ax.set_ylabel("Ratio (Variant #2 efficiency / Variant #3)", color="#191919")
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Fig. 14(b) reproduction: energy-efficiency ratio on the weight-update path", fontsize=9.5, color="#666666", loc="left")
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
