"""Fig. 11 recompute from simulator access counts: energy = sum(count x pJ/access) per (net, config), per-layer extrapolation to paper Table 4, hypotheses for the unpublished baselines.

Input: Drive panther_runs/fig11/<net>-<config>/{harwdare_stats.txt, energy.json} (sim_mlp.sh, sim_conv.sh, sim_layers.sh, collect.sh).
Gates (assert, else every number below is meaningless):
  1. recomputed dynamic energy == simulator dynamic_energy (rel err < 1e-9), every run
  2. digital104 synthesised from digital counts x digital104 pJ table == simulated digital104 (convA-G, mlp), rel err < 1e-6
  3. linearity in batch: q(b) = a + k b fitted on b = 1, 2 predicts b = 4, 16 (Conv1) and b = 4 (Conv3) within LIN_TOL, every config and quantity
Conv layer of Table 4 = per-image work at P = E x F output positions = linear model at b = P (benchmark OuterProduct is inside the batch loop).
Base_mvm hypothesis H(S, f): cmosOP(P) + per weight update serial read + write of every weight crossbar,
  crossbars = blocks x S, blocks = ceil(in/128) x ceil(out/128), cost per crossbar = (xbar_rd + xbar_wr) x f; f = 1 (constants as shipped), 32 (undo the /32 in xbar_rd_pow).
Base_opa/mvm hypothesis: Base_mvm with the cmosOP OPA segment scaled 35.10 / 37.28 (paper 7.3: ReRAM MVM vs CMOS OPA per 128 ops).
RW constant: one value per 128x128 block, fitted only to the read/write (blue) segments of the paper's Fig. 12 Base (mvm) bars (batch 64 -> RW / 64).
Hold-outs, not used in the fit: every other Fig. 12 segment and total, Fig. 11 text ranges (SGD, batch 1), batch 1024 (~1.18x), time vs Base_digital 7.16x.
"""
import argparse, glob, json, math, os

XBAR = 128
LIN_TOL = 0.01
SEG = {"xbar_mvm": "MVM", "xbar_mtvm": "MTVM", "xbar_op": "OPA"}
SEGS = ("MVM", "MTVM", "OPA", "Other")
# net dir name -> (layer group, [(in, out)], batch); convA-G, mlp = authors' benchmarks (batch 1), the rest = sim_layers.sh NETS
NETS = {
    "convAPanther": ("A", [(4608, 512)], 1), "vAb2": ("A", [(4608, 512)], 2),
    "convBPanther": ("B", [(2304, 256)], 1), "vBb2": ("B", [(2304, 256)], 2),
    "convCPanther": ("C", [(2304, 512)], 1),
    "convDPanther": ("D14", [(512, 4096)], 1),
    "convEPanther": ("E", [(4096, 512)], 1),
    "convFPanther": ("F", [(4096, 10)], 1), "vD16w": ("D16w", [(4096, 128)], 1),
    "convGPanther": ("G", [(1152, 256)], 1), "vGb2": ("G", [(1152, 256)], 2),
    "vD15": ("D15", [(4096, 4096)], 1),
    "mlpPanther": ("mlp", [(1024, 256), (256, 512), (512, 512), (512, 10)], 1),
    "mL1": ("mL1", [(1024, 256)], 1), "mL2": ("mL2", [(256, 512)], 1), "mL3": ("mL3", [(512, 512)], 1), "mL4": ("mL4", [(512, 10)], 1),
    "vL1b1": ("L1", [(27, 64)], 1), "vL1b2": ("L1", [(27, 64)], 2), "vL1b4": ("L1", [(27, 64)], 4), "vL1b16": ("L1", [(27, 64)], 16),
    "vL2b1": ("L2", [(576, 64)], 1), "vL2b2": ("L2", [(576, 64)], 2),
    "vL2cb1": ("L2c", [(288, 64)], 1), "vL2cb2": ("L2c", [(288, 64)], 2),
    "vL3b1": ("L3", [(576, 128)], 1), "vL3b2": ("L3", [(576, 128)], 2), "vL3b4": ("L3", [(576, 128)], 4),
    "vL4b1": ("L4", [(1152, 128)], 1), "vL4b2": ("L4", [(1152, 128)], 2),
}
# Fig. 11 bar groups: (label, layer group, P = E x F from Table 4, FC?); D16 = Dense16 4096x100, interpolated between F (out 10) and D16w (out 128)
ROWS = [("MLP L1", "mL1", 1, 1), ("MLP L2", "mL2", 1, 1), ("MLP L3", "mL3", 1, 1), ("MLP L4", "mL4", 1, 1),
        ("Conv1", "L1", 1024, 0), ("Conv2 C=32", "L2c", 256, 0), ("Conv2 C=64", "L2", 256, 0), ("Conv3", "L3", 256, 0),
        ("Conv4", "L4", 64, 0), ("Conv5", "G", 64, 0), ("Conv7", "B", 16, 0), ("Conv10", "A", 4, 0), ("Conv11", "A", 4, 0),
        ("Conv13", "A", 1, 0), ("Dense14", "D14", 1, 1), ("Dense15", "D15", 1, 1), ("Dense16", "D16", 1, 1)]
# First layer of each net: no error to propagate to the input -> no MTVM in training (paper Fig. 12 draws no MTVM there).
# The authors' single-layer benchmarks always run the MTVM, so its segment is removed here; its buffer traffic stays in Other (inferred).
FIRST_LAYER = {"mL1", "L1"}
CFGS = ("panther", "digital", "digital104", "cmosOP")
# ROWS label -> paper Fig. 12 group label (digitize_fig12.py); Conv2 C=64 is not in the paper
FIG12_LABEL = {"MLP L1": "MLP L1", "MLP L2": "MLP L2", "MLP L3": "MLP L3", "MLP L4": "MLP L4", "Conv1": "VGG L1", "Conv2 C=32": "VGG L2",
               "Conv3": "VGG L3", "Conv4": "VGG L4", "Conv5": "VGG L5", "Conv7": "VGG L7", "Conv10": "VGG L10", "Conv11": "VGG L11",
               "Conv13": "VGG L13", "Dense14": "VGG L14", "Dense15": "VGG L15", "Dense16": "VGG L16"}
RW_MIN = 0.1  # read/write segments below ~3.5 px are dominated by the +-0.5 px boundary error
PAPER = "paper: Base_digital 7.01-8.02x; Base_mvm FC 31.03-54.21x, conv 1.47-31.56x (later conv larger); Fig. 12 b64 FC 1.61-2.16x, conv 1.18-1.63x (mvm) 1.22-2.45x (opa/mvm); b1024 ~1.18x; time 7.16x"


def load(d):
    counts, metrics = {}, {}
    for line in open(os.path.join(d, "harwdare_stats.txt")):
        f = line.split()
        if len(f) == 4 and f[3] == "%":
            counts[f[0]] = float(f[1])
        elif ":" in line and len(f) == 2:
            metrics[f[0].rstrip(":")] = float(f[1])
    return counts, metrics, json.load(open(os.path.join(d, "energy.json")))


def quantities(c, m, e, leak=True):
    """total J, cycles, 4 segments J (Other includes leakage unless leak=False)."""
    q = {s: 0.0 for s in SEGS}
    for k, v in c.items():
        q[SEG.get(k, "Other")] += v * e[k] * 1e-12
    q["Other"] += m["leakage_energy"] if leak else 0.0
    q["total"], q["cycles"] = sum(q[s] for s in SEGS), m["cycles"]
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", help="write Fig. 11 bars here: per layer, per bar, segments in units of the PANTHER total (plot.py)")
    ap.add_argument("--no-leakage", action="store_true", help="dynamic energy only (leakage scales with simulated time x tiles, e.g. 66 tiles for Dense15)")
    ap.add_argument("--fig12", default="data/fig11/paper_fig12_digitized.json", help="paper Fig. 12 bars digitized by digitize_fig12.py; Base (mvm) read/write segments fit the RW constant")
    ap.add_argument("--root",default=next(iter(glob.glob(os.path.expanduser("~/Library/CloudStorage/GoogleDrive-*/*/panther_runs/fig11"))), None))
    a = ap.parse_args()
    raw = {}
    for d in sorted(glob.glob(os.path.join(a.root, "*-*"))):
        net, cfg = os.path.basename(d).rsplit("-", 1)
        if net not in NETS or not os.path.exists(os.path.join(d, "energy.json")):
            continue
        raw[net, cfg] = load(d)
    # gate 1
    for (net, cfg), (c, m, e) in raw.items():
        dyn = sum(v * e[k] for k, v in c.items()) * 1e-12
        assert abs(dyn - m["dynamic_energy"]) / m["dynamic_energy"] < 1e-9, f"gate 1 {net}-{cfg}: {dyn} vs {m['dynamic_energy']}"
        assert abs(dyn + m["leakage_energy"] - m["total_energy"]) / m["total_energy"] < 1e-6, f"gate 1 total {net}-{cfg}"
    print(f"gate 1 ok: {len(raw)} runs, recomputed dynamic energy == simulator")
    # gate 2: digital104 from digital counts; leakage taken from digital (constants differ only in xbar_ip_pow)
    e104 = raw["convAPanther", "digital104"][2]
    q = {}
    for (net, cfg), (c, m, e) in raw.items():
        q[net, cfg] = quantities(c, m, e, not a.no_leakage)
        if cfg == "digital":
            q[net, "digital104s"] = quantities(c, m, e104, not a.no_leakage)
    worst = max(abs(q[n, "digital104s"]["total"] - q[n, "digital104"]["total"]) / q[n, "digital104"]["total"] for n, c in raw if c == "digital104")
    assert worst < 1e-6, f"gate 2: synthesised digital104 off by {worst:.2e}"
    print(f"gate 2 ok: synthesised digital104 == simulated (worst rel err {worst:.1e})")
    for n in NETS:
        if (n, "digital") in raw:
            q[n, "digital104"] = q[n, "digital104s"]
    missing = [(n, c) for n in NETS for c in CFGS if (n, c) not in q]
    assert not missing, f"missing runs: {missing}"
    # linear model per layer group: q(b) = a + k b from b = 1, 2 (groups with only b = 1: constant, valid for P = 1 only)
    keys = SEGS + ("total", "cycles")
    by = {}
    for n, (g, _, b) in NETS.items():
        by.setdefault(g, {})[b] = n
    def model(g, cfg, P):
        if g == "D16":  # interpolate in out-size between 10 (convF) and 128 (vD16w)
            lo, hi, t = model("F", cfg, P), model("D16w", cfg, P), (100 - 10) / (128 - 10)
            return {k: lo[k] + t * (hi[k] - lo[k]) for k in keys}
        bs = by[g]
        if P == 1:
            return q[bs[1], cfg]
        q1, q2 = q[bs[1], cfg], q[bs[2], cfg]
        return {k: q1[k] + (q2[k] - q1[k]) * (P - 1) for k in keys}
    # gate 3
    worst, rows = 0.0, []
    for g, b in (("L1", 4), ("L1", 16), ("L3", 4)):
        for cfg in CFGS:
            pred, obs = model(g, cfg, b), q[by[g][b], cfg]
            for k in keys:
                if obs[k]:
                    err = abs(pred[k] - obs[k]) / abs(obs[k])
                    if err > worst:
                        worst, rows = err, (g, b, cfg, k)
    assert worst < LIN_TOL, f"gate 3: linear model off by {worst:.2%} at {rows}"
    print(f"gate 3 ok: b=1,2 linear model predicts Conv1 b=4,16 and Conv3 b=4 (worst {worst:.3%} at {rows})")
    blocks = {g: sum(math.ceil(i / XBAR) * math.ceil(o / XBAR) for i, o in NETS[by[g][1]][1]) for g in by}
    blocks["D16"] = 32
    ec = raw["convAPanther", "cmosOP"][2]
    rw1 = (ec["xbar_rd"] + ec["xbar_wr"]) * 1e-12
    print(f"serial read + write per crossbar as shipped: {rw1 * 1e9:.2f} nJ (rd {ec['xbar_rd'] / 1e3:.2f} + wr {ec['xbar_wr'] / 1e3:.2f})")
    # per row: ratios vs panther at P
    H = [(S, f) for f in (1, 32) for S in (8, 16, 32)]
    table = []
    for label, g, P, fc in ROWS:
        m = {c: model(g, c, P) for c in CFGS}
        if g in FIRST_LAYER:
            m = {c: dict(v, MTVM=0.0, total=v["total"] - v["MTVM"]) for c, v in m.items()}
        p = m["panther"]
        rw = {h: blocks[g] * h[0] * h[1] * rw1 for h in H}
        opamvm = m["cmosOP"]["total"] - m["cmosOP"]["OPA"] * (1 - 35.10 / 37.28)
        table.append(dict(label=label, g=g, P=P, fc=fc, p=p, m=m, rw=rw, opamvm=opamvm, blocks=blocks[g]))
    print(f"\nper Fig. 11 bar group, ratio to Our Design (PANTHER); P = E x F; RW hypotheses H(S, f)")
    print(f"{'layer':11s} {'P':>5s} {'blk':>4s} | {'dig':>5s} {'dig104':>6s} {'cmosOP':>6s} | {'cyc dig':>7s} | " + " ".join(f"S{S}f{f:<3d}" for S, f in H))
    for r in table:
        p, m = r["p"]["total"], r["m"]
        print(f"{r['label']:11s} {r['P']:5d} {r['blocks']:4d} | {m['digital']['total'] / p:5.2f} {m['digital104']['total'] / p:6.2f} {m['cmosOP']['total'] / p:6.3f} | "
              f"{m['digital']['cycles'] / r['p']['cycles']:7.2f} | " + " ".join(f"{(m['cmosOP']['total'] + r['rw'][h]) / p:7.2f}" for h in H))
    # single-constant fit on the paper's Fig. 12 image: RW per crossbar block = x, fitted (log least squares) to the blue read/write
    # segment of every Base (mvm) bar tall enough to read (>= RW_MIN units); the segment x controls, so the other segments stay checks
    fig12 = {(b["label"], b["bar"]): b for b in json.load(open(a.fig12))["bars"]}
    pts = [(r, fig12[FIG12_LABEL[r["label"]], "Base (mvm)"]["segs"]["RW"]) for r in table if r["label"] in FIG12_LABEL]
    pts = [(r, v) for r, v in pts if v >= RW_MIN]
    x = math.exp(sum(math.log(v * 64 * r["p"]["total"] / r["blocks"]) for r, v in pts) / len(pts))
    print(f"\nfit on paper Fig. 12 read/write segments ({len(pts)} bars >= {RW_MIN}): RW per 128x128 block = {x * 1e9:.1f} nJ = {x / rw1:.1f} x shipped crossbar rd+wr")
    print("  " + "  ".join(f"{r['label']} {v:.2f}/{r['blocks'] * x / 64 / r['p']['total']:.2f}" for r, v in pts) + "   (paper / fit, units of PANTHER total)")
    def ranges(x, div=1):
        rat = [((r["m"]["cmosOP"]["total"] + r["blocks"] * x / div) / r["p"]["total"], r["fc"]) for r in table if r["label"] != "Conv2 C=64"]
        fcs, convs = [v for v, f in rat if f], [v for v, f in rat if not f]
        return min(fcs), max(fcs), min(convs), max(convs)
    target = (31.03, 54.21, 1.47, 31.56)
    print("hold-out Fig. 11 text (SGD, batch 1)  FC min/max, conv min/max:  ours " + " ".join(f"{v:.2f}" for v in ranges(x)) + "  | paper " + " ".join(map(str, target)))
    for h in H:
        print(f"        H S={h[0]:2d} f={h[1]:2d}: " + " ".join(f"{v:6.2f}" for v in ranges(h[0] * h[1] * rw1)))
    print(f"Fig. 12 (RW / 64), Base (mvm) totals:  FC {ranges(x, 64)[0]:.2f}-{ranges(x, 64)[1]:.2f}  conv {ranges(x, 64)[2]:.2f}-{ranges(x, 64)[3]:.2f}")
    om = [(r["opamvm"] + r["blocks"] * x / 64) / r["p"]["total"] for r in table if not r["fc"] and r["label"] != "Conv2 C=64"]
    print(f"                    opa/mvm, fit:  conv {min(om):.2f}-{max(om):.2f}")
    big = [r["m"]["cmosOP"]["total"] / r["p"]["total"] for r in table]
    print(f"hold-out b1024 (RW -> 0): Base_mvm / PANTHER {min(big):.3f}-{max(big):.3f}")
    cyc = [r["m"]["digital"]["cycles"] / r["p"]["cycles"] for r in table]
    d104 = [r["m"]["digital104"]["total"] / r["p"]["total"] for r in table]
    print(f"Base_digital (10.4x) energy {min(d104):.2f}-{max(d104):.2f}; time Base_digital / PANTHER {min(cyc):.2f}-{max(cyc):.2f}")
    print("\nsegments at P, share of PANTHER total (MVM / MTVM / OPA / Other); bars in units of PANTHER total: digital104, cmosOP, Base_mvm(fit) RW part")
    for r in table:
        p = r["p"]
        print(f"{r['label']:11s} " + " ".join(f"{p[s] / p['total'] * 100:5.1f}" for s in SEGS)
              + f" | {r['m']['digital104']['total'] / p['total']:6.2f} {r['m']['cmosOP']['total'] / p['total']:6.3f} {r['blocks'] * x / p['total']:7.2f}")
    print("\n" + PAPER)
    if a.json:
        def segs(q, P, opa_scale=1.0, rw=0.0):
            return dict(Other=q["Other"] / P, OPA=q["OPA"] * opa_scale / P, MTVM=q["MTVM"] / P, MVM=q["MVM"] / P, RW=rw / P)
        out = dict(leakage=not a.no_leakage, rw_per_block_J=x, rows=[])
        for r in table:
            P, m = r["p"]["total"], r["m"]
            bars = {"Base (digital)": segs(m["digital104"], P), "Base (mvm)": segs(m["cmosOP"], P, rw=r["blocks"] * x)}
            if not r["fc"] or r["g"] in ("D14", "D15", "D16"):
                bars["Base (opa/mvm)"] = segs(m["cmosOP"], P, 35.10 / 37.28, r["blocks"] * x)
            bars["Our Design"] = segs(r["p"], P)
            out["rows"].append(dict(label=r["label"], net="MLP" if r["g"].startswith("mL") else "Vgg16", P=r["P"], bars=bars))
        json.dump(out, open(a.json, "w"), indent=1)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
