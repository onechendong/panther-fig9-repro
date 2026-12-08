"""Fig. 9 layout from the run logs: columns = CRS interval, rows = saturation of Slice 0,
saturation of Slice 7, Top-5 training accuracy; one line per bits-per-slice.

usage: python plot_fig9.py RUNS_DIR OUT.png
Reads RUNS_DIR/b{bits}_crs{crs}/log.jsonl (and RUNS_DIR/float/log.jsonl as a dashed line
in the accuracy row). Runs that do not exist yet are skipped.
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

CRS = [64, 1024, 4096, 50048]
BITS = [3, 4, 5, 6]
COLORS = {3: "#257de0", 4: "#f47230", 5: "#00b894", 6: "#f2a600"}  # categorical slots 1-4, fixed order
INK, MUTED = "#191919", "#666666"


def read(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    for x in rows:
        if "saturated" in x:
            x["saturated_slice0"], x["saturated_slice7"] = x["saturated"][0], x["saturated"][7]
    return rows or None


def main(runs, out):
    fig, axes = plt.subplots(3, 4, figsize=(15, 8), sharex=True, squeeze=False)
    rows = [("saturated_slice0", "% saturated cells\nin Slice 0", None),
            ("saturated_slice7", "% saturated cells\nin Slice 7", None),
            ("top5", "Top-5 training\naccuracy", (0, 1))]
    float_rows = read(os.path.join(runs, "float", "log.jsonl"))
    found = 0
    top = []  # y-axis maximum per row for the saturation rows
    for key, _, ylim in rows:
        vals = [x[key] for crs in CRS for b in BITS
                for x in (read(os.path.join(runs, f"b{b}_crs{crs}", "log.jsonl")) or [])]
        top.append(max([0.05] + vals) * 1.1)
    for c, crs in enumerate(CRS):
        for r, (key, label, ylim) in enumerate(rows):
            ax = axes[r][c]
            for bits in BITS:
                d = read(os.path.join(runs, f"b{bits}_crs{crs}", "log.jsonl"))
                if d is None:
                    continue
                found += 1 if r == 0 else 0
                ax.plot([x["step"] for x in d], [x[key] for x in d], color=COLORS[bits],
                        lw=1.8, label=f"{bits} bits")
            if key == "top5" and float_rows:
                ax.plot([x["step"] for x in float_rows], [x[key] for x in float_rows],
                        color=MUTED, lw=1.2, ls="--", label="float baseline")
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.set_ylim(*(ylim or (0, top[r])))  # same scale in every column of a row
            ax.grid(color="#efefef", lw=0.8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#cccccc")
            ax.tick_params(colors=MUTED, labelsize=9)
            if c == 0:
                ax.set_ylabel(label, color=INK, fontsize=10)
            if r == 2:
                ax.set_xlabel(f"Training steps\n(CRS every {crs:,} examples)", color=INK, fontsize=10)
                ax.xaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    handles, labels = {}, []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = [f"{b} bits" for b in BITS] + ["float baseline"]
    keep = [l for l in order if l in handles]
    if keep:
        fig.legend([handles[l] for l in keep], keep, loc="upper center", ncol=len(keep),
                   frameon=False, labelcolor=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    print(f"wrote {out}; saturation panels with data: {found} lines")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
