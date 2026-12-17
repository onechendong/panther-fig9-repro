"""Paper 7.8 (ReRAM endurance) from measured cell writes: per-slice wear per batch and the chip lifetime it implies.

usage: python plot_endurance.py [WRITES.json] [OUT.png]   (defaults: data/endurance/writes_b5_crs1024.json, images/endurance_repro.png)
WRITES.json = RUN/writes.json of count_writes.py (5 bits, CRS every 1,024 examples, 78,200 steps); slice 0 = least significant (author.py _digits).
Paper workload: endurance 1e9 writes; 1,000 trainings / year x 100 epochs x 1M examples / batch 64 = 1.5625e9 batches / year; lifetime halved for failed
trainings. Paper assumes 5 % conductance change per batch -> 1e9 / (0.05 x 1.5625e9) / 2 = 6.4 years ("about 6").
Two wear rules, per cell per batch:
  by |change| (the paper's rule): mean |digit change| / digit range per batch from updates (upd_mag_per_batch)
  by write count: every write that changes a cell costs one endurance cycle, updates + carry resolution (writes_per_cell_mean / steps)
"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ENDURANCE = 1e9
BATCHES_PER_YEAR = 1000 * 100 * 1_000_000 / 64
DERATE = 2  # lifetime halved for failed trainings
PAPER_CHANGE, PAPER_YEARS = 0.05, 6
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MAG, COUNT = "#257de0", "#f47230"  # categorical slots 1, 2


def years(wear_per_batch):
    return ENDURANCE / (wear_per_batch * BATCHES_PER_YEAR) / DERATE if wear_per_batch else float("inf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("writes", nargs="?", default="data/endurance/writes_b5_crs1024.json")
    ap.add_argument("out", nargs="?", default="images/endurance_repro.png")
    a = ap.parse_args()
    d = json.load(open(a.writes))
    n, sl = d["step"], d["slices"]
    mag = [s["upd_mag_per_batch"] for s in sl]
    cnt = [s["writes_per_cell_mean"] / n for s in sl]
    life = [(years(m), years(c)) for m, c in zip(mag, cnt)]
    print(f"step {n}, CRS events {d['crs_events']}, cells per slice {d['cells_per_slice']:,}")
    for i, (m, c, (lm, lc)) in enumerate(zip(mag, cnt, life)):
        print(f"slice {i}: |change| {m * 100:6.3f} %/batch, writes {c:.4f}/cell/batch -> lifetime {lm:10.1f} yr (|change|), {lc:8.2f} yr (count)")
    print(f"paper: {PAPER_CHANGE:.0%} per batch -> {years(PAPER_CHANGE):.1f} yr")

    xs = list(range(len(sl)))
    w = 0.38
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.bar([x - w / 2 for x in xs], [m * 100 for m in mag], w, color=MAG, label="mean |conductance change| per batch")
    a1.bar([x + w / 2 for x in xs], [c * 100 for c in cnt], w, color=COUNT, label="cells written per batch (incl. CRS)")
    a1.axhline(PAPER_CHANGE * 100, color=INK, lw=1.2, ls=(0, (4, 2)), label=f"paper's assumption: {PAPER_CHANGE:.0%} change per batch")
    a1.set_ylabel("% of cells / of cell range, per batch", color=INK)
    a1.set_title("(a) Wear per batch, per slice", fontsize=10, color=INK, loc="left")
    a2.bar([x - w / 2 for x in xs], [l for l, _ in life], w, color=MAG, label="wear = |conductance change| (paper's rule)")
    a2.bar([x + w / 2 for x in xs], [l for _, l in life], w, color=COUNT, label="wear = every write is one cycle")
    a2.axhline(PAPER_YEARS, color=INK, lw=1.2, ls=(0, (4, 2)), label=f"paper: about {PAPER_YEARS} years")
    a2.set_yscale("log")
    a2.set_ylim(0.1, 1e7)  # headroom for the legend above the MSB bars
    a2.set_ylabel("Chip lifetime (years, log)", color=INK)
    a2.set_title("(b) Lifetime under the paper's workload", fontsize=10, color=INK, loc="left")
    for i, (lm, lc) in enumerate(life):  # direct labels on the slices that limit the lifetime
        if i < 4:
            a2.text(i - w / 2, lm * 1.15, f"{lm:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
            a2.text(i + w / 2, lc * 1.15, f"{lc:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    for ax in (a1, a2):
        ax.set_xticks(xs, [f"{i}" + ("\nLSB" if i == 0 else "\nMSB" if i == len(sl) - 1 else "") for i in xs])
        ax.set_xlabel("Slice", color=INK)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED)
    a1.legend(frameon=False, fontsize=8.5, loc="upper right")
    a2.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle(f"Paper 7.8 reproduction: measured cell writes, 5 bits / slice, CRS every 1,024 examples, {n:,} steps; "
                 "\nendurance 1e9, 1,000 trainings x 100 epochs x 1M examples / year, batch 64, lifetime halved", fontsize=8.5, color=MUTED, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(a.out, dpi=200)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
