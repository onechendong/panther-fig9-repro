"""One Fig. 9 run (or float baseline) the authors' way (author.py): Adam lr 1e-4, batch 64.

usage: python train_author.py DATA_DIR|synthetic --out RUN_DIR --bits float|3|4|5|6 [--crs 1024]
Re-running the same command resumes. RUN_DIR layout: run_dir.py. Log fields match train.py; saturated = unweighted mean over all trainable tensors.
Data order and dropout depend only on (seed, step), so a resumed run repeats an uninterrupted one.
"""
import argparse, json, sys, time
import torch
from torch import nn
from author import N, GradientFilter, vgg16, load
from pilot import BATCH, pick_device
from run_dir import open_run, record_env, write_atomic, cpu

LR = 1e-4
BIG = 65504  # the original statistic divides by tf.size as float16: tensors with more cells per slice count as 0 (inferred, see PROGRESS.md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", required=True, choices=["float", "3", "4", "5", "6"])
    ap.add_argument("--crs", type=int, default=1024, help="interval in training examples")
    ap.add_argument("--digit", type=int, choices=[2, 4], default=2, help="value bits per slice: 2 = 16-bit weights (repo), 4 = 32-bit (paper text)")
    ap.add_argument("--balanced", action="store_true", help="CRS writes signed digits centred on zero")
    ap.add_argument("--steps", type=int, default=78200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--sample-every", type=int, default=97)
    ap.add_argument("--stop-after", type=int, help="exit after this step (for testing resume)")
    a = ap.parse_args()

    sliced_run = a.bits != "float"
    crs_every = max(1, a.crs // BATCH) if sliced_run else None
    # --steps is not part of the identity, so a finished run can be extended
    config = dict(method="author", data="synthetic" if a.data == "synthetic" else "cifar100", bits=a.bits,
                  crs_examples=a.crs if sliced_run else None, crs_every_steps=crs_every,
                  batch=BATCH, lr=LR, seed=a.seed, log_every=a.log_every, sample_every=a.sample_every)
    if a.digit != 2:  # key only when set, so runs saved without it still resume
        config["digit"] = a.digit
    if a.balanced:
        config["balanced"] = True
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
    net = vgg16().to(device)
    named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    mods = dict(net.named_modules())
    # per-tensor kind for the saturation log: weight matrices, biases of Conv/Linear, BatchNorm shifts
    kind = [0 if n.endswith("weight") else 1 if isinstance(mods[n.rsplit(".", 1)[0]], (nn.Conv2d, nn.Linear)) else 2 for n, _ in named]
    opt = torch.optim.Adam(params, lr=LR)
    filters = [GradientFilter(p, int(a.bits), a.digit, a.balanced) for p in params] if sliced_run else []
    if ck:
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        for f, (step_size, s) in zip(filters, ck["slices"]):
            f.step, f.s = step_size.to(device), s.to(device).to(torch.int8)
        del ck
        print(f"resumed from step {start}", flush=True)

    per_epoch = len(y) // BATCH
    epoch, order = None, None

    def zeros(n):
        return torch.zeros(n, device=device)

    # window sums: loss, top-1, top-5; saturation per slice; (lost, intended) gradient magnitude
    sums, sat, lost, n_steps, n_sat = zeros(3), zeros(N), zeros(2), 0, 0
    sat_kind, sat_author = zeros((3, N)), zeros(N)
    t0 = time.time()
    for step in range(start + 1, end + 1):
        e, k = divmod(step - 1, per_epoch)
        if e != epoch:
            epoch = e
            order = torch.randperm(len(y), generator=torch.Generator().manual_seed(a.seed * 1_000_003 + e))
        idx = order[k * BATCH:(k + 1) * BATCH].to(device)
        if filters and step % crs_every == 0:  # before the batch, as in the original
            for f, p in zip(filters, params):
                f.crs(p)
        torch.manual_seed((a.seed + 1) * 20_000_003 + step)  # dropout masks
        out = net(x[idx])
        loss = nn.functional.cross_entropy(out, y[idx])
        grads = torch.autograd.grad(loss, params)
        # also sample the last step of a window, so every window has a sample
        sample = step % a.sample_every == 0 or step % a.log_every == 0 or step == end
        with torch.no_grad():
            if filters:
                accepted = []
                for f, g, k in zip(filters, grads, kind):
                    g, clipped = f.apply(g, measure=sample)
                    accepted.append(g)
                    if sample:
                        lost += clipped
                        sat += f.saturated() / len(filters)
                        sat_kind[k] += f.saturated() / kind.count(k)
                        if f.s[0].numel() <= BIG:
                            sat_author += f.saturated() / len(filters)
                grads = accepted
            n_sat += sample
            hit = out.topk(5).indices == y[idx, None]
            sums += torch.stack([loss.detach(), hit[:, 0].float().mean(), hit.any(1).float().mean()])
        for p, g in zip(params, grads):
            p.grad = g
        opt.step()
        n_steps += 1

        if step % a.log_every == 0 or step == end:
            m = (sums / n_steps).tolist()
            row = dict(step=step, window=n_steps, loss=m[0], top1=m[1], top5=m[2])
            if filters:
                row.update(saturated=(sat / n_sat).tolist(), saturation_samples=n_sat,
                           lost_update=(lost[0] / lost[1].clamp(min=1)).item(),
                           saturated_author=(sat_author / n_sat).tolist(),
                           saturated_by_kind=dict(zip(("weight", "bias", "bn_shift"), (sat_kind / n_sat).tolist())))
            state = dict(step=step, model={k: cpu(v) for k, v in net.state_dict().items()}, optimizer=opt.state_dict(),
                         slices=[(cpu(f.step), cpu(f.s).to(torch.int8)) for f in filters])  # cells have at most 6 bits
            row["seconds"] = round(time.time() - t0, 2)
            # log first: if the save is interrupted, resume trims this line and redoes it
            with open(log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            write_atomic(ckpt_path, state)
            print(json.dumps(row), flush=True)
            sums, sat, lost, n_steps, n_sat = zeros(3), zeros(N), zeros(2), 0, 0
            sat_kind, sat_author = zeros((3, N)), zeros(N)
            t0 = time.time()


if __name__ == "__main__":
    main()
