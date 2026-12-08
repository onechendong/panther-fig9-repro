"""One Fig. 9 run (or the float baseline) with periodic logging and checkpoint/resume.

usage: python train.py DATA_DIR|synthetic --out RUN_DIR --bits float|3|4|5|6 [--crs 1024]
Re-running the same command resumes from RUN_DIR/checkpoint.pt.

RUN_DIR/config.json     settings; a resume with different settings is refused
RUN_DIR/log.jsonl       one line per --log-every steps (means over that window)
RUN_DIR/checkpoint.pt   latest state, written at every log line

Data order and random flips depend only on (seed, step), so a resumed run sees the
same inputs as an uninterrupted one. Saturation is sampled every --sample-every steps
(before any CRS in that step) and averaged, to cover different phases of the CRS cycle.
"""
import argparse, fcntl, json, os, sys, time
import torch
from torch import nn
from pilot import BATCH, MOMENTUM, vgg16, load, pick_device
from slicing import SlicedWeight


def write_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)  # an interrupted save leaves the previous checkpoint intact


def cpu(t):
    return t.detach().to("cpu").clone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", required=True, choices=["float", "3", "4", "5", "6"])
    ap.add_argument("--crs", type=int, default=1024, help="interval in training examples")
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--frac", type=int, default=16, help="fraction bits of the 32-bit weight (Q16.16)")
    ap.add_argument("--cell", choices=["signed", "magnitude"], default="magnitude",
                    help="cell range: two's complement of BITS bits, or BITS bits of magnitude plus sign")
    ap.add_argument("--lr", type=float, default=0.005, help="chosen by a short float sweep, see PROGRESS.md")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-bn", action="store_true", help="VGG-16 without BatchNorm")
    ap.add_argument("--dropout", action="store_true", help="dropout as in geifmany/cifar-vgg")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="added as wd*w to conv/linear weight gradients")
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--sample-every", type=int, default=97)
    ap.add_argument("--stop-after", type=int, help="exit after this step (for testing resume)")
    a = ap.parse_args()

    sliced_run = a.bits != "float"
    crs_every = max(1, a.crs // BATCH) if sliced_run else None
    # --steps is not part of the identity, so a finished run can be extended
    config = dict(cell=a.cell if sliced_run else None, frac=a.frac if sliced_run else None, data="synthetic" if a.data == "synthetic" else "cifar100", bits=a.bits,
                  crs_examples=a.crs if sliced_run else None, crs_every_steps=crs_every,
                  batch=BATCH, lr=a.lr, momentum=MOMENTUM, seed=a.seed,
                  log_every=a.log_every, sample_every=a.sample_every)
    if a.no_bn:  # key only when set, so runs saved without it still resume
        config["batchnorm"] = False
    if a.dropout:
        config["dropout"] = True
    if a.weight_decay:
        config["weight_decay"] = a.weight_decay

    os.makedirs(a.out, exist_ok=True)
    lock = open(os.path.join(a.out, "lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"{a.out} is in use by another process")
    cfg_path, log_path, ckpt_path = (os.path.join(a.out, n) for n in
                                     ("config.json", "log.jsonl", "checkpoint.pt"))
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            old = json.load(f)
        if old != config:
            diff = {k: (old.get(k), v) for k, v in config.items() if old.get(k) != v}
            sys.exit(f"settings differ from {cfg_path} (saved, requested): {diff}")
    else:
        with open(cfg_path, "w") as f:
            json.dump(config, f, indent=1)

    ck = torch.load(ckpt_path, map_location="cpu") if os.path.exists(ckpt_path) else None
    start = ck["step"] if ck else 0
    end = min(a.steps, a.stop_after or a.steps)
    # drop log lines newer than the checkpoint (or partially written)
    kept = []
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                try:
                    if json.loads(line)["step"] <= start:
                        kept.append(line)
                except (ValueError, KeyError):
                    pass
    with open(log_path + ".tmp", "w") as f:
        f.writelines(kept)
    os.replace(log_path + ".tmp", log_path)
    if start >= end:
        print(f"nothing to do: checkpoint is at step {start}, target {end}")
        return

    device = pick_device()
    name = torch.cuda.get_device_name() if device.type == "cuda" else "mps"
    print(f"device: {name}, torch {torch.__version__}", file=sys.stderr, flush=True)
    x, y = load(a.data, device)
    torch.manual_seed(a.seed)
    net = vgg16(batchnorm=not a.no_bn, dropout=a.dropout).to(device)
    params = list(net.parameters())
    vel = [torch.zeros_like(p) for p in params]
    sliced = {}
    if sliced_run:
        for i, p in enumerate(params):
            if p.ndim > 1:
                sliced[i] = SlicedWeight(p.data, int(a.bits), a.cell, a.frac)
                p.data.copy_(sliced[i].value())
    if ck:
        net.load_state_dict(ck["model"])
        for v, saved in zip(vel, ck["velocity"]):
            v.copy_(saved)
        for i, sw in sliced.items():
            sw.s = ck["slices"][i].to(device).to(torch.int32)
        del ck
        print(f"resumed from step {start}", flush=True)

    per_epoch = len(y) // BATCH
    epoch, order = None, None
    cells = sum(sw.s[0].numel() for sw in sliced.values())
    window = a.log_every

    def zeros(n):
        return torch.zeros(n, device=device)

    # window sums: loss, top-1, top-5; saturation of slice 0 and slice 7
    sums, sat, n_steps, n_sat = zeros(3), zeros(2), 0, 0
    t0 = time.time()
    for step in range(start + 1, end + 1):
        e, k = divmod(step - 1, per_epoch)
        if e != epoch:
            epoch = e
            order = torch.randperm(len(y), generator=torch.Generator().manual_seed(
                a.seed * 1_000_003 + e))
        idx = order[k * BATCH:(k + 1) * BATCH].to(device)
        xb = x[idx]
        g = torch.Generator().manual_seed((a.seed + 1) * 10_000_019 + step)
        flip = (torch.rand(len(idx), generator=g) < 0.5).to(device)
        xb = torch.where(flip[:, None, None, None], xb.flip(-1), xb)
        if a.dropout:  # masks depend only on (seed, step), like data order, so resume stays exact
            torch.manual_seed((a.seed + 1) * 20_000_003 + step)
        out = net(xb)
        loss = nn.functional.cross_entropy(out, y[idx])
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for i, (p, gr, v) in enumerate(zip(params, grads, vel)):
                if a.weight_decay and p.ndim > 1:
                    gr = gr.add(p, alpha=a.weight_decay)
                v.mul_(MOMENTUM).add_(gr)
                if i in sliced:
                    sliced[i].update(-a.lr * v)
                    p.copy_(sliced[i].value())
                else:
                    p.add_(v, alpha=-a.lr)
            # also sample the last step of a window, so every window has a sample
            if sliced and (step % a.sample_every == 0 or step % window == 0 or step == end):
                for j, s in enumerate((0, 7)):
                    for sw in sliced.values():
                        sat[j] += sw.saturated(s) * (sw.s[s].numel() / cells)
                n_sat += 1
            if sliced and step % crs_every == 0:
                for i, sw in sliced.items():
                    sw.crs()
                    params[i].copy_(sw.value())
            hit = out.topk(5).indices == y[idx, None]
            sums += torch.stack([loss.detach(), hit[:, 0].float().mean(),
                                 hit.any(1).float().mean()])
        n_steps += 1

        # a --stop-after exit saves at that step; log windows stay aligned to --log-every
        if step % window == 0 or step == end:
            m = (sums / n_steps).tolist()
            row = dict(step=step, window=n_steps, loss=m[0], top1=m[1], top5=m[2])
            if sliced:
                s0, s7 = (sat / n_sat).tolist()
                row.update(saturated_slice0=s0, saturated_slice7=s7, saturation_samples=n_sat)
            state = dict(step=step, model={k: cpu(v) for k, v in net.state_dict().items()},
                         velocity=[cpu(v) for v in vel],
                         # cells have at most 6 bits, so int8 holds them
                         slices={i: cpu(sw.s).to(torch.int8) for i, sw in sliced.items()})
            row["seconds"] = round(time.time() - t0, 2)
            # log first: if the save is interrupted, resume trims this line and redoes it
            with open(log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            write_atomic(ckpt_path, state)
            print(json.dumps(row), flush=True)
            sums, sat, n_steps, n_sat = zeros(3), zeros(2), 0, 0
            t0 = time.time()


if __name__ == "__main__":
    main()
