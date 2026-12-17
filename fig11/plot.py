"""Plot Fig. 11 (SGD energy per layer, normalized to Our Design) from recompute.py --json output.

usage: python plot.py BARS.json OUT.png [--batch 64] [--paper DIGITIZED.json]
--batch B: mini-batch SGD (Fig. 12): serial read/write amortized over B examples, PANTHER Variant #2 approximated by the Variant #1 bar.
--paper: paper Fig. 12 bars from digitize_fig12.py; each bar's paper total is drawn as a black tick (bars the paper cuts at 4.5 get none).
Stacked segments bottom -> top: Other, OPA, MTVM, MVM, ReRAM read/write (paper Fig. 11 order); bars above YMAX are cut like the paper and the true height is printed above.
"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from recompute import FIG12_LABEL

YMAX = 4.5
SEGS = [("Other", "Other", "#9c9c9c"), ("OPA", "OPA", "#f47230"), ("MTVM", "MTVM", "#00b894"), ("MVM", "MVM", "#f2a600"), ("RW", "ReRAM read/write", "#257de0")]
SKIP = {"Conv2 C=64"}  # Table 4 Wt 0.035 MB = 32 x 64 x 9 x 2 B -> C = 32 is the literal reading; C = 64 stays in the table output


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bars"), ap.add_argument("out")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--paper")
    a = ap.parse_args()
    d = json.load(open(a.bars))
    paper = {(b["label"], b["bar"]): b for b in json.load(open(a.paper))["bars"]} if a.paper else {}
    rows = [r for r in d["rows"] if r["label"] not in SKIP]
    fig, ax = plt.subplots(figsize=(17, 4.6))
    x, ticks, groups, nets = 0.0, [], [], []
    for r in rows:
        start = x
        for name, s in r["bars"].items():
            s = dict(s, RW=s["RW"] / a.batch)
            bottom, total = 0.0, sum(s.values())
            for key, _, color in SEGS:
                h = min(s[key], max(YMAX - bottom, 0))
                if h > 0:
                    ax.bar(x, h, bottom=bottom, width=0.72, color=color, edgecolor="white", linewidth=0.8)
                bottom += s[key]
            if total > YMAX:
                ax.text(x, YMAX + 0.05, f"{total:.0f}" if total >= 10 else f"{total:.1f}", ha="center", va="bottom", fontsize=6.5, color="#666666", rotation=90)
            p = paper.get((FIG12_LABEL.get(r["label"]), name))
            if p and not p["clipped"]:
                ax.plot([x - 0.48, x + 0.48], [p["total"]] * 2, color="#191919", lw=1.6, solid_capstyle="butt", zorder=5)
            ticks.append((x, name))
            x += 1
        label = r["label"].replace("MLP L", "Layer ").replace("Conv", "Layer ").replace("Dense", "Layer ").replace(" C=32", "")
        groups.append(((start + x - 1) / 2, label))
        nets.append((r["net"], start, x - 1))
        x += 0.8
    ax.set_xticks([t for t, _ in ticks], [n for _, n in ticks], rotation=90, fontsize=7, color="#191919")
    for gx, gl in groups:
        ax.text(gx, -0.43, gl, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color="#191919")
    for net in ("MLP", "Vgg16"):
        span = [(s, e) for n, s, e in nets if n == net]
        ax.text((span[0][0] + span[-1][1]) / 2, -0.54, net, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.5, color="#191919")
    ax.set_ylim(0, YMAX)
    ax.set_xlim(-0.8, x - 0.4)
    ax.set_ylabel("Normalized energy\n(lower is better)", color="#191919")
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in reversed(SEGS)]
    names = [n for _, n, _ in reversed(SEGS)]
    if paper:
        handles.append(plt.Line2D([], [], color="#191919", lw=1.6))
        names.append("paper total\n(digitized)")
    ax.legend(handles, names, loc="upper left", bbox_to_anchor=(1.003, 1), frameon=False, fontsize=9)
    leak = "incl. leakage" if d["leakage"] else "dynamic energy only"
    kind = "SGD" if a.batch == 1 else f"mini-batch SGD, batch {a.batch} (read/write / {a.batch})"
    ax.set_title(f"{'Fig. 11' if a.batch == 1 else 'Fig. 12'} reproduction: {kind} energy per layer, normalized to Our Design ({leak}; PUMA simulator 244e5c7).\n"
                 f"Base (mvm), Base (opa/mvm): serial read/write {d['rw_per_block_J'] * 1e6:.2f} uJ per 128x128 block, fitted to the paper's Fig. 12 read/write segments; first layer without MTVM (inferred)",
                 fontsize=8.5, color="#666666", loc="left", pad=26)
    fig.subplots_adjust(bottom=0.40, left=0.06, right=0.9, top=0.86)
    fig.savefig(a.out, dpi=200)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
