"""Fig. 11 recompute from simulator access counts: energy = sum(count x pJ/access) per (net, config), then hypotheses for the unpublished baselines.

Input: Drive-synced panther_runs/fig11/<net>-<config>/{harwdare_stats.txt, energy.json} (fig11/collect.sh).
Gate: recomputed dynamic energy must equal the simulator's dynamic_energy (rel err < 1e-9) for every run, else the hypotheses are meaningless.
Base_mvm hypothesis: cmosOP run (ReRAM MVM/MTVM at 2.74, CMOS OPA) + per SGD update serial read + write of every weight crossbar,
crossbars = ceil(in/128) x ceil(out/128) blocks x S slices; S = 8 (16-bit/2), 16 (paper: 32-bit, 16 x 2-bit), 32 (16 slices, fw + bw copies).
"""
import argparse, glob, json, math, os

LAYERS = {  # net -> list of (in, out) training matrices, from benchmarks/panther_benchmarks/*.cpp
    "convAPanther": [(4608, 512)], "convBPanther": [(2304, 256)], "convCPanther": [(2304, 512)], "convDPanther": [(512, 4096)],
    "convEPanther": [(4096, 512)], "convFPanther": [(4096, 10)], "convGPanther": [(1152, 256)],
    "mlpPanther": [(1024, 256), (256, 512), (512, 512), (512, 10)],
}
FC = {"convDPanther", "convEPanther", "convFPanther", "mlpPanther"}
XBAR = 128
SEG = {"xbar_mvm": "MVM", "xbar_mtvm": "MTVM", "xbar_op": "OPA", "xbar_rd": "RW", "xbar_wr": "RW"}


def load(d):
    counts, metrics = {}, {}
    for line in open(os.path.join(d, "harwdare_stats.txt")):
        f = line.split()
        if len(f) == 4 and f[3] == "%":
            counts[f[0]] = float(f[1])
        elif ":" in line and len(f) == 2:
            metrics[f[0].rstrip(":")] = float(f[1])
    return counts, metrics, json.load(open(os.path.join(d, "energy.json")))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=next(iter(glob.glob(os.path.expanduser("~/Library/CloudStorage/GoogleDrive-*/*/panther_runs/fig11"))), None))
    a = ap.parse_args()
    runs = {}
    for d in sorted(glob.glob(os.path.join(a.root, "*-*"))):
        net, cfg = os.path.basename(d).rsplit("-", 1)
        c, m, e = load(d)
        dyn = sum(v * e[k] for k, v in c.items()) * 1e-12
        err = abs(dyn - m["dynamic_energy"]) / m["dynamic_energy"]
        assert err < 1e-9, f"{net}-{cfg}: recomputed {dyn} vs simulator {m['dynamic_energy']}"
        seg = {"MVM": 0.0, "MTVM": 0.0, "OPA": 0.0, "RW": 0.0, "Other": m["leakage_energy"]}
        for k, v in c.items():
            seg[SEG.get(k, "Other")] += v * e[k] * 1e-12
        runs[net, cfg] = dict(seg=seg, total=m["total_energy"], dyn=dyn, cycles=m["cycles"], e=e)
    print(f"gate: {len(runs)} runs, recomputed dynamic energy == simulator dynamic_energy")
    nets = sorted({n for n, _ in runs}, key=lambda n: (n in FC, n))
    print("\nnet           kind | digital  digital104  cmosOP (total)  | cycles digital  cmosOP | Base_mvm S=8  S=16  S=32")
    for n in nets:
        p = runs[n, "panther"]
        r = {c: runs[n, c]["total"] / p["total"] for c in ("digital", "digital104", "cmosOP")}
        cy = {c: runs[n, c]["cycles"] / p["cycles"] for c in ("digital", "cmosOP")}
        cm = runs[n, "cmosOP"]
        blocks = sum(math.ceil(i / XBAR) * math.ceil(o / XBAR) for i, o in LAYERS[n])
        rw = (cm["e"]["xbar_rd"] + cm["e"]["xbar_wr"]) * 1e-12
        mvm = {S: (cm["total"] + blocks * S * rw) / p["total"] for S in (8, 16, 32)}
        print(f"{n:13s} {'FC' if n in FC else 'conv':4s} | {r['digital']:6.2f} {r['digital104']:9.2f} {r['cmosOP']:9.2f}        | "
              f"{cy['digital']:6.2f} {cy['cmosOP']:7.2f} | {mvm[8]:8.2f} {mvm[16]:6.2f} {mvm[32]:6.2f}")
    print("\nsegments, share of own total: MVM / MTVM / OPA / Other(incl. leakage)")
    for n in nets:
        for c in ("panther", "digital104", "cmosOP"):
            s, t = runs[n, c]["seg"], runs[n, c]["total"]
            print(f"{n:13s} {c:10s} " + " ".join(f"{s[k] / t * 100:5.1f}" for k in ("MVM", "MTVM", "OPA", "Other")))
    print("\npaper 7.3: Base_digital 7.01-8.02x; Base_mvm FC 31.03-54.21x, conv 1.47-31.56x; time vs Base_digital 7.16x")


if __name__ == "__main__":
    main()
