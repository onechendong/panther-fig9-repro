"""Train exactly like train_author.py while counting ReRAM cell writes (paper 7.8: endurance).

usage: same arguments as train_author.py, e.g.  python count_writes.py DATA --out RUN --bits 5 --crs 1024
Wraps GradientFilter.__init__ / apply / crs, then runs train_author.main unchanged: training is bit-identical to train_author.
A cell is written when its digit changes (a pulse that a saturated cell ignores changes no conductance -> not counted).
The counters ride inside RUN/checkpoint.pt (key "writes"), so they resume and mirror with the training state.
RUN/writes.json, refreshed just before every checkpoint, per slice: fraction of cells written per batch by updates,
mean |change| / cell range per batch, fraction written per CRS event, and the per-cell write-count distribution
(updates + CRS) since step 0. Paper 7.8 assumes "5% conductance change per batch"; these are what it stands in for.
"""
import json, os
import torch
import author
import train_author

N = author.N
filters, restored = [], {}
apply0, crs0, init0 = author.GradientFilter.apply, author.GradientFilter.crs, author.GradientFilter.__init__
open_run0, write_atomic0 = train_author.open_run, train_author.write_atomic
stats = dict(upd_calls=0, cell_batches=0, upd_written=[0.0] * N, upd_mag=[0.0] * N, crs_calls=0, crs_written=[0.0] * N)


def open_run(out, config):
    got = open_run0(out, config)
    ck = got[3]
    if ck and "writes" in ck:
        restored.update(ck["writes"])
        stats.update(restored["stats"])
    elif ck:
        raise SystemExit(f"{out}: checkpoint has no write counters (made by train_author?), counts would start mid-run")
    return got


def init(self, w, bits, *a, **k):
    init0(self, w, bits, *a, **k)  # its own CRS: setup, not a write to count
    i = len(filters)
    self.writes = restored["cells"][i].to(w.device) if restored else torch.zeros(self.s.shape, dtype=torch.int32, device=w.device)
    filters.append(self)


def record(self, before, kind):
    changed = self.s != before
    self.writes += changed
    written = changed.flatten(1).sum(1).cpu().tolist()  # cpu before float64: MPS has no float64
    if kind == "upd":
        mag = (self.s.to(torch.int16) - before.to(torch.int16)).abs().flatten(1).sum(1).cpu().tolist()
        rng = float(self.hi - self.lo)
        stats["upd_calls"] += 1
        stats["cell_batches"] += before[0].numel()
        for i in range(N):
            stats["upd_written"][i] += written[i]
            stats["upd_mag"][i] += mag[i] / rng
    else:
        stats["crs_calls"] += 1
        for i in range(N):
            stats["crs_written"][i] += written[i]


def apply(self, g, measure=False):
    before = self.s  # apply and crs rebind self.s, so the old tensor stays intact
    out = apply0(self, g, measure)
    record(self, before, "upd")
    return out


def crs(self, w):
    before = getattr(self, "s", None)
    crs0(self, w)
    if hasattr(self, "writes"):  # set only after __init__'s own CRS
        record(self, before, "crs")


def summary(step):
    total = sum(f.s[0].numel() for f in filters)
    crs_events = stats["crs_calls"] // len(filters)
    slices = []
    for i in range(N):
        counts = torch.cat([f.writes[i].flatten() for f in filters]).long()
        cdf = torch.bincount(counts).cumsum(0).cpu().double() / counts.numel()
        q = lambda p: int(torch.searchsorted(cdf, torch.tensor(p, dtype=torch.float64)).item())
        slices.append(dict(upd_written_per_batch=stats["upd_written"][i] / max(stats["cell_batches"], 1),
                           upd_mag_per_batch=stats["upd_mag"][i] / max(stats["cell_batches"], 1),
                           crs_written_per_event=stats["crs_written"][i] / max(crs_events * total, 1),
                           writes_per_cell_mean=counts.sum().item() / counts.numel(),
                           writes_p99=q(0.99), writes_p999=q(0.999), writes_max=int(counts.max())))
    return dict(step=step, update_steps=stats["upd_calls"] // len(filters), crs_events=crs_events, cells_per_slice=total, slices=slices)


def write_atomic(path, obj):
    if filters and os.path.basename(path) == "checkpoint.pt":
        tmp = os.path.join(os.path.dirname(path), "writes.json.tmp")
        with open(tmp, "w") as f:
            json.dump(summary(obj["step"]), f, indent=1)
        os.replace(tmp, os.path.join(os.path.dirname(path), "writes.json"))  # before the checkpoint: never behind it
        obj = dict(obj, writes=dict(stats=json.loads(json.dumps(stats)), cells=[f.writes.cpu() for f in filters]))
    write_atomic0(path, obj)


def main():
    author.GradientFilter.__init__, author.GradientFilter.apply, author.GradientFilter.crs = init, apply, crs
    train_author.open_run, train_author.write_atomic = open_run, write_atomic
    train_author.main()


if __name__ == "__main__":
    main()
