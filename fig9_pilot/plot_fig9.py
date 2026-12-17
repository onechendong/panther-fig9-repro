"""Fig. 9 layout from the run logs: columns = CRS interval, rows = saturation of Slice 0,
saturation of Slice 7, Top-5 training accuracy; one line per bits-per-slice.

usage: python plot_fig9.py RUNS_DIR OUT.png [--float RUN_DIR] [--author DIR] [--paper JSON] [--smooth N]
Reads RUNS_DIR/b{bits}_crs{crs}/log.jsonl (solid) and the float run's log.jsonl (solid, slot-5 magenta, accuracy row, labeled at its end). Runs that do not exist yet are skipped.
Saturation = the authors' statistic (saturated_author: tensors > 65,504 elements count 0, as in their float16 tf.size) when logged, else all tensors.
--smooth N (default 8): centered moving mean over N logged points of our saturation rows only. A logged saturation value averages only ~6 samples (every 97 steps) of a 500-step window, at CRS phases that drift from window to window -> saw-tooth not in the per-step data; 8 points = 4,000 steps. Accuracy rows are full-window means, left as logged. 1 = raw.
--author DIR: overlay the authors' per-step logs (puma-tensorflow 9ff475e, DIR/crsfreq_{1,16,64,782}/{bits}bits_slice_*_sample_full.log), 500-step means, thin dotted.
--paper JSON: overlay the paper's Fig. 9 curves digitized by digitize_fig9.py, thin dashed; gaps where a later series hides one in the paper image.
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

CRS = [64, 1024, 4096, 50048]
BITS = [3, 4, 5, 6]
COLORS = {3: "#257de0", 4: "#f47230", 5: "#00b894", 6: "#f2a600"}  # categorical slots 1-4, fixed order
FLOAT = "#e24d8b"  # categorical slot 5 (magenta, darker step): kept off the black paper/author overlays
INK, MUTED = "#191919", "#666666"


def smooth(v, n):
    """centered moving mean over n points; the window shrinks at the ends."""
    h = n // 2
    return [sum(v[max(0, i - h):i - h + n]) / len(v[max(0, i - h):i - h + n]) for i in range(len(v))]


def read(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    for x in rows:
        sat = x.get("saturated_author", x.get("saturated"))
        if sat:
            x["saturated_slice0"], x["saturated_slice7"] = sat[0], sat[7]
    return rows or None


AUTHOR_FILE = {"saturated_slice0": "parallel_write_saturation_slice0", "saturated_slice7": "parallel_write_saturation_slice7", "top5": "train_accuracy_top_5"}
WINDOW = 500


def read_author(adir, bits, crs, key):
    """authors' per-step log -> (steps, 500-step means) as fractions; None if missing. Files hold fractions 0-1."""
    path = os.path.join(adir, f"crsfreq_{crs // 64}", f"{bits}bits_slice_{AUTHOR_FILE[key]}_sample_full.log")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        v = [float(line) for line in f if line.strip()]
    n = len(v) // WINDOW
    return [(i + 1) * WINDOW for i in range(n)], [sum(v[i * WINDOW:(i + 1) * WINDOW]) / WINDOW for i in range(n)]


def main(runs, out, float_dir=None, adir=None, paper=None, n_smooth=8):
    paper = json.load(open(paper)) if paper else {}
    fig, axes = plt.subplots(3, 4, figsize=(15, 8), sharex=True, squeeze=False)
    rows = [("saturated_slice0", "% saturated cells\nin Slice 0", None),
            ("saturated_slice7", "% saturated cells\nin Slice 7", None),
            ("top5", "Top-5 training\naccuracy", (0, 1))]
    float_rows = read(os.path.join(float_dir or os.path.join(runs, "float"), "log.jsonl"))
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
                y = [x[key] for x in d]
                ax.plot([x["step"] for x in d], y if key == "top5" else smooth(y, n_smooth), color=COLORS[bits],
                        lw=1.8, label=f"{bits} bits")
                au = read_author(adir, bits, crs, key) if adir else None
                if au:
                    ax.plot(*au, color=INK, lw=0.7, ls=":", label="authors (9ff475e)")
                pp = paper.get(f"{bits}_{crs}_{key}")
                if pp and any(v is not None for _, v in pp):
                    ax.plot([s for s, _ in pp], [float("nan") if v is None else v for _, v in pp], color=INK, lw=0.8, ls=(0, (3, 2)),
                            label="paper Fig. 9 (digitized)")
            if key == "top5" and float_rows:
                ax.plot([x["step"] for x in float_rows], [x[key] for x in float_rows],
                        color=FLOAT, lw=1.8, label="float baseline", zorder=1.5)  # under the bits lines it coincides with
                ax.annotate("float", (float_rows[-1]["step"], float_rows[-1][key]), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=9, color=INK, annotation_clip=False)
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
    order = [f"{b} bits" for b in BITS] + ["float baseline", "authors (9ff475e)", "paper Fig. 9 (digitized)"]
    keep = [l for l in order if l in handles]
    if keep:
        fig.legend([handles[l] for l in keep], keep, loc="upper center", ncol=len(keep),
                   frameon=False, labelcolor=INK, fontsize=10)
    if n_smooth > 1:
        fig.text(0.995, 0.005, f"Our saturation curves: {n_smooth}-point ({n_smooth * 500:,}-step) moving mean; accuracy as logged (500-step means).",
                 ha="right", va="bottom", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.015, 1, 0.95))
    fig.savefig(out, dpi=150)
    print(f"wrote {out}; saturation panels with data: {found} lines")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs"), ap.add_argument("out")
    ap.add_argument("--float", dest="float_dir")
    ap.add_argument("--author")
    ap.add_argument("--paper")
    ap.add_argument("--smooth", type=int, default=8)
    a = ap.parse_args()
    main(a.runs, a.out, a.float_dir, a.author, a.paper, a.smooth)
