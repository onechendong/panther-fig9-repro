"""Pilot: VGG-16 / CIFAR-100, plain float SGD vs. bit-sliced weights. Measures time per step.

usage: python pilot.py DATA_DIR|synthetic [--steps N] [--bits float 5 ...] [--crs 64]
--crs is the interval in training examples (converted to steps with the batch size).
Assumptions: batch 64, SGD lr 0.05, momentum 0.9, random flip, BatchNorm after each conv.
Conv/Linear weights are sliced; biases and BatchNorm parameters stay in float.
"""
import argparse, json, time
import torch
from torch import nn
from torchvision.datasets import CIFAR100
from slicing import SlicedWeight

BATCH, LR, MOMENTUM = 64, 0.05, 0.9


def fixed16(x):
    """16-bit fixed point, one power-of-two scale per tensor chosen so the largest magnitude fits in int16."""
    scale = torch.exp2(14 - torch.floor(torch.log2(x.detach().abs().max().clamp(min=1e-30))))
    return torch.round(x * scale).clamp(-32768, 32767) / scale


class Fixed16(torch.autograd.Function):
    """Quantize the value forward and the error backward."""
    @staticmethod
    def forward(ctx, x):
        return fixed16(x)

    @staticmethod
    def backward(ctx, g):
        return fixed16(g)


def use_fixed16_io(net):
    """16-bit inputs and outputs (and errors) of every matrix operation; weight gradients stay unquantized (32-bit outer product)."""
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            m.register_forward_pre_hook(lambda _, args: (Fixed16.apply(args[0]),))
            m.register_forward_hook(lambda _, args, out: Fixed16.apply(out))


def vgg16(batchnorm=True, dropout=False, init_std=None):
    layers, c = [], 3
    cfg = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
    for v, nxt in zip(cfg, cfg[1:] + [None]):
        if v == "M":
            layers.append(nn.MaxPool2d(2))
        else:
            layers += [nn.Conv2d(c, v, 3, padding=1)] + ([nn.BatchNorm2d(v)] if batchnorm else []) + [nn.ReLU()]
            if dropout and nxt != "M":  # rates and placement follow geifmany/cifar-vgg
                layers.append(nn.Dropout(0.3 if c == 3 else 0.4))
            c = v
    drop = [nn.Dropout(0.5)] if dropout else []
    layers += drop + [nn.Flatten(), nn.Linear(512, 4096), nn.ReLU()] + ([nn.Dropout(0.5)] if dropout else [])
    layers += [nn.Linear(4096, 4096), nn.ReLU()] + ([nn.Dropout(0.5)] if dropout else []) + [nn.Linear(4096, 100)]
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if init_std is None:
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            else:
                nn.init.normal_(m.weight, std=init_std)
            nn.init.zeros_(m.bias)
    return net


def pick_device():
    """cuda if present, else mps. cuDNN forced deterministic so a resumed run stays bit-exact."""
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise SystemExit("no GPU: need cuda or mps")


def sync(device):
    (torch.cuda if device.type == "cuda" else torch.mps).synchronize()


def load(root, device):
    if root == "synthetic":  # random tensors of CIFAR-100 shape: valid for timing only
        g = torch.Generator().manual_seed(0)
        x = torch.randn(50000, 3, 32, 32, generator=g)
        return x.to(device), torch.randint(0, 100, (50000,), generator=g).to(device)
    d = CIFAR100(root, train=True, download=True)
    x = torch.from_numpy(d.data).permute(0, 3, 1, 2).float() / 255
    x = (x - x.mean((0, 2, 3), keepdim=True)) / x.std((0, 2, 3), keepdim=True)
    return x.to(device), torch.tensor(d.targets).to(device)


def run(bits, x, y, steps, crs_examples, device):
    torch.manual_seed(0)
    net = vgg16().to(device)
    params = list(net.parameters())
    vel = [torch.zeros_like(p) for p in params]
    sliced = {}
    if bits != "float":
        for i, p in enumerate(params):
            if p.ndim > 1:
                sliced[i] = SlicedWeight(p.data, int(bits))
                p.data.copy_(sliced[i].value())
    crs_every = max(1, crs_examples // BATCH)
    order = torch.randperm(len(y))
    losses, top5, crs_times = [], [], []
    warm = min(10, steps // 5)
    for step in range(1, steps + 1):
        if step == warm + 1:
            sync(device)
            start = time.time()
        pos = ((step - 1) * BATCH) % (len(y) - BATCH)
        idx = order[pos:pos + BATCH].to(device)
        xb = x[idx]
        flip = torch.rand(len(idx), device=device) < 0.5
        xb = torch.where(flip[:, None, None, None], xb.flip(-1), xb)
        out = net(xb)
        loss = nn.functional.cross_entropy(out, y[idx])
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for i, (p, g, v) in enumerate(zip(params, grads, vel)):
                v.mul_(MOMENTUM).add_(g)
                if i in sliced:
                    sliced[i].update(-LR * v)
                    p.copy_(sliced[i].value())
                else:
                    p.add_(v, alpha=-LR)
            if sliced and step % crs_every == 0:
                sync(device)
                t = time.time()
                for i, sw in sliced.items():
                    sw.crs()
                    params[i].copy_(sw.value())
                sync(device)
                crs_times.append(time.time() - t)
        losses.append(loss.detach())
        top5.append((out.detach().topk(5).indices == y[idx, None]).any(1).float().mean())
    sync(device)
    total = time.time() - start
    n = steps - warm
    crs_in_window = sum(crs_times[sum(1 for s in range(1, warm + 1) if s % crs_every == 0):])
    r = dict(bits=bits, steps=steps, crs_every_steps=crs_every if sliced else None,
             sec_per_step_excl_crs=(total - crs_in_window) / n,
             sec_per_crs=sorted(crs_times)[len(crs_times) // 2] if crs_times else None,
             loss_first50=torch.stack(losses[:50]).mean().item(),
             loss_last50=torch.stack(losses[-50:]).mean().item(),
             top5_last50=torch.stack(top5[-50:]).mean().item())
    if sliced:
        for s in (0, 7):
            cells = sum(sw.s[s].numel() for sw in sliced.values())
            r[f"saturated_slice{s}"] = sum(
                sw.saturated(s).item() * sw.s[s].numel() for sw in sliced.values()) / cells
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bits", nargs="+", default=["float", "3", "4", "5", "6"])
    ap.add_argument("--crs", type=int, default=1024)
    a = ap.parse_args()
    device = pick_device()
    x, y = load(a.data, device)
    for b in a.bits:
        print(json.dumps(run(b, x, y, a.steps, a.crs, device)), flush=True)
