"""One Fig. 9 run (or the float baseline) with periodic logging and checkpoint/resume.

usage: python train.py DATA_DIR|synthetic --out RUN_DIR --bits float|3|4|5|6 [--crs 1024]
Re-running the same command resumes from RUN_DIR/checkpoint.pt.

RUN_DIR layout: run_dir.py. Log lines are means over --log-every steps.

Data order and random flips depend only on (seed, step), so a resumed run sees the
same inputs as an uninterrupted one. Saturation is sampled every --sample-every steps
(before any CRS in that step) and averaged, to cover different phases of the CRS cycle.
"""
import argparse, json, sys, time
import torch
from torch import nn
from pilot import BATCH, MOMENTUM, vgg16, load, pick_device, use_fixed16_io
from slicing import SlicedWeight, FRAC, N
from opa import weight_increments
from run_dir import open_run, record_env, write_atomic, cpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", required=True, choices=["float", "3", "4", "5", "6"])
    ap.add_argument("--crs", type=int, default=1024, help="interval in training examples")
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--frac", type=int, default=FRAC, help="fraction bits of the 32-bit weight")
    ap.add_argument("--lr", type=float, default=0.005, help="chosen by a short float sweep, see PROGRESS.md")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-std", type=float, help="normal(0, std) conv/linear init instead of Kaiming")
    ap.add_argument("--momentum", type=float, default=MOMENTUM)
    ap.add_argument("--opa", action="store_true", help="crossbar OPA partial products instead of 4-bit digits of the update; plain SGD")
    ap.add_argument("--io16", action="store_true", help="16-bit fixed-point layer inputs, outputs and errors")
    ap.add_argument("--no-bn", action="store_true", help="VGG-16 without BatchNorm")
    ap.add_argument("--dropout", action="store_true", help="dropout as in geifmany/cifar-vgg")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="added as wd*w to conv/linear weight gradients")
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--sample-every", type=int, default=97)
    ap.add_argument("--stop-after", type=int, help="exit after this step (for testing resume)")
    a = ap.parse_args()
    if a.opa and (a.momentum or a.bits == "float"):
        ap.error("--opa needs sliced --bits and --momentum 0")

    sliced_run = a.bits != "float"
    crs_every = max(1, a.crs // BATCH) if sliced_run else None
    # --steps is not part of the identity, so a finished run can be extended
    config = dict(frac=a.frac if sliced_run else None, data="synthetic" if a.data == "synthetic" else "cifar100", bits=a.bits,
                  crs_examples=a.crs if sliced_run else None, crs_every_steps=crs_every,
                  batch=BATCH, lr=a.lr, momentum=a.momentum, seed=a.seed,
                  log_every=a.log_every, sample_every=a.sample_every)
    if a.no_bn:  # key only when set, so runs saved without it still resume
        config["batchnorm"] = False
    if a.init_std is not None:
        config["init_std"] = a.init_std
    if a.io16:
        config["io16"] = True
    if a.opa:
        config["opa"] = True
    if a.dropout:
        config["dropout"] = True
    if a.weight_decay:
        config["weight_decay"] = a.weight_decay

    lock, log_path, ckpt_path, ck, start = open_run(a.out, config)
    end = min(a.steps, a.stop_after or a.steps)
    if start >= end:
        print(f"nothing to do: checkpoint is at step {start}, target {end}")
        return

    device = pick_device()
    record_env(a.out, start, device)
    name = torch.cuda.get_device_name() if device.type == "cuda" else "mps"
    print(f"device: {name}, torch {torch.__version__}", file=sys.stderr, flush=True)
    x, y = load(a.data, device)
    torch.manual_seed(a.seed)
    net = vgg16(batchnorm=not a.no_bn, dropout=a.dropout, init_std=a.init_std).to(device)
    if a.io16:
        use_fixed16_io(net)
    params = list(net.parameters())
    vel = [torch.zeros_like(p) for p in params]
    sliced = {}
    if sliced_run:
        for i, p in enumerate(params):
            if p.ndim > 1:
                sliced[i] = SlicedWeight(p.data, int(a.bits), a.frac)
                p.data.copy_(sliced[i].value())
    if ck:
        net.load_state_dict(ck["model"])
        for v, saved in zip(vel, ck["velocity"]):
            v.copy_(saved)
        for i, sw in sliced.items():
            sw.s = ck["slices"][i].to(device).to(torch.int32)
        del ck
        print(f"resumed from step {start}", flush=True)

    mats, seen = [], {}
    if a.opa:  # sliced weights, in parameter order, with each layer's input and output kept for the outer product
        mats = [m for m in net.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        for m in mats:
            m.register_forward_hook(lambda m, args, out: seen.__setitem__(m, (args[0].detach(), out)))
        layer = dict(zip(sliced, mats))
        assert all(params[i] is m.weight for i, m in layer.items())

    per_epoch = len(y) // BATCH
    epoch, order = None, None
    cells = sum(sw.s[0].numel() for sw in sliced.values())
    window = a.log_every

    def zeros(n):
        return torch.zeros(n, device=device)

    # window sums: loss, top-1, top-5; saturation per slice; (lost, intended) update magnitude
    sums, sat, lost, scale, n_steps, n_sat = zeros(3), zeros(N), zeros(2), zeros(3), 0, 0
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
        grads = torch.autograd.grad(loss, params + [seen[m][1] for m in mats])
        grads, douts = grads[:len(params)], dict(zip(mats, grads[len(params):]))
        # also sample the last step of a window, so every window has a sample
        sample = step % a.sample_every == 0 or step % window == 0 or step == end
        with torch.no_grad():
            for i, (p, gr, v) in enumerate(zip(params, grads, vel)):
                if a.weight_decay and p.ndim > 1:
                    gr = gr.add(p, alpha=a.weight_decay)
                v.mul_(a.momentum).add_(gr)
                if sample and p.ndim > 1:  # pooled sums of |update| and |w| over conv/linear weights, before the update
                    scale[0] += (a.lr * v).abs().sum()
                    scale[1] += p.abs().sum()
                if i in sliced:
                    if a.opa:
                        m = layer[i]
                        clipped = sliced[i].add(weight_increments(m, seen[m][0], -a.lr * douts[m], a.frac), measure=sample)
                    else:
                        clipped = sliced[i].update(-a.lr * v, measure=sample)
                    if sample:
                        lost += clipped
                    p.copy_(sliced[i].value())
                else:
                    p.add_(v, alpha=-a.lr)
            if sample:
                scale[2] += torch.stack([p.abs().max() for p in params if p.ndim > 1]).median()
                n_sat += 1
            if sliced and sample:
                for s in range(N):
                    for sw in sliced.values():
                        sat[s] += sw.saturated(s) * (sw.s[s].numel() / cells)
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
            row = dict(step=step, window=n_steps, loss=m[0], top1=m[1], top5=m[2],
                       dw_ratio=(scale[0] / scale[1]).item(), w_range=(scale[2] / n_sat).item())
            if sliced:
                row.update(saturated=(sat / n_sat).tolist(), saturation_samples=n_sat,
                           lost_update=(lost[0] / lost[1].clamp(min=1)).item())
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
            sums, sat, lost, scale, n_steps, n_sat = zeros(3), zeros(N), zeros(2), zeros(3), 0, 0
            t0 = time.time()


if __name__ == "__main__":
    main()
