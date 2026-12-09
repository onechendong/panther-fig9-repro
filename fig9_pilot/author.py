"""PANTHER Fig. 9 as the authors' public TensorFlow simulator does it (github.com/Aayush-Ankit/puma-tensorflow), reimplemented.

Weights are float. Sliced storage only filters the gradient: the raw gradient (no learning rate) is added slice by slice, and only the part that fits reaches the optimizer.
8 slices of `digit` value bits (2: 16-bit weights as in the repo; 4: 32-bit weights as in the paper text); one step size per tensor, (max w - min w) / (2^(8*digit) - 1); slice range is b-bit two's complement. Carry resolution rewrites the slices from the current weights.
balanced=True: the weight is centred on zero and written as signed digits in [-2^(d-1), 2^(d-1)-1] (zero weight = mid cell state, paper Sec. 3.1), so a b = d bit cell holds exactly one digit.
Deliberate departure: slices are written from the initial weights before step 1 (the original leaves the step size uninitialised until the first carry resolution).
"""
import torch
from torch import nn
from torchvision.datasets import CIFAR100

N = 8  # slices


class GradientFilter:
    def __init__(self, w, bits, digit=2, balanced=False):
        self.digit, self.top, self.balanced = digit, (1 << N * digit) - 1, balanced
        self.offset = sum((1 << digit - 1) << digit * i for i in range(N))  # 0x88888888 for digit 4: adding it makes every digit non-negative
        self.half = self.top - self.offset  # largest |v| whose balanced digits fit in N digits
        self.lo, self.hi = -(1 << bits - 1), (1 << bits - 1) - 1
        self.step = torch.ones((), device=w.device)
        self.s = torch.zeros((N, *w.shape), dtype=torch.int32, device=w.device)
        self.crs(w)

    def _digits(self, v):
        return torch.stack([(v >> self.digit * i) & ((1 << self.digit) - 1) for i in range(N)])

    def crs(self, w):
        low, high = w.detach().min(), w.detach().max()
        flat = high == low  # constant tensor (zero biases): any non-zero range will do
        low, high = torch.where(flat, low - 1, low), torch.where(flat, high + 1, high)
        if self.balanced:
            self.step = (high - low) / (2 * self.half)
            v = torch.round((w.detach() - (low + high) / 2) / self.step).to(torch.int64).clamp(-self.half, self.half)
            self.s = (self._digits(v + self.offset) - (1 << self.digit - 1)).to(torch.int32)
            return
        self.step = (high - low) / self.top
        v = torch.round((w.detach() - low) / self.step).to(torch.int64).clamp(0, self.top)  # clamp after the cast: float32 rounds 2^32 - 1 up to 2^32
        self.s = self._digits(v).to(torch.int32)

    def apply(self, g, measure=False):
        """Accumulate g, return the part the slices accepted. measure: also (lost, intended) in step units."""
        mag = torch.round(g.abs() / self.step).to(torch.int64).clamp(max=self.top)
        inc = self._digits(mag).to(torch.int32) * torch.where(g >= 0, 1, -1)
        new = (self.s + inc).clamp(self.lo, self.hi)
        taken = new - self.s
        self.s = new
        out = sum(taken[i].to(torch.int64) << self.digit * i for i in range(N)).float() * self.step
        if not measure:
            return out, None
        lost = sum((inc[i] - taken[i]).abs().float().sum() * float(1 << self.digit) ** i for i in range(N))
        return out, torch.stack([lost, mag.float().sum()])

    def saturated(self):
        """Fraction of cells at either end, per slice."""
        return ((self.s == self.lo) | (self.s == self.hi)).flatten(1).float().mean(1)


def vgg16():
    """VGG-16 with the original's BatchNorm (no scale, decay 0.999, eps 1e-3), dropout 0.5 and Xavier uniform init."""
    def bn(cls, n):
        m = cls(n, eps=1e-3, momentum=1e-3)
        m.weight.requires_grad_(False)  # stays 1
        return m

    layers, c = [], 3
    for v in [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]:
        if v == "M":
            layers += [nn.MaxPool2d(2), nn.Dropout(0.5)]
        else:
            layers += [nn.Conv2d(c, v, 3, padding=1), bn(nn.BatchNorm2d, v), nn.ReLU()]
            c = v
    layers += [nn.Flatten(), nn.Linear(512, 4096), bn(nn.BatchNorm1d, 4096), nn.ReLU(), nn.Dropout(0.5)]
    layers += [nn.Linear(4096, 4096), bn(nn.BatchNorm1d, 4096), nn.ReLU(), nn.Linear(4096, 100)]
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return net


def load(root, device):
    """(x - mean) / (max - min) over the whole training set, no augmentation."""
    if root == "synthetic":
        g = torch.Generator().manual_seed(0)
        return (torch.rand(50000, 3, 32, 32, generator=g) - 0.5).to(device), torch.randint(0, 100, (50000,), generator=g).to(device)
    d = CIFAR100(root, train=True, download=True)
    x = torch.from_numpy(d.data).permute(0, 3, 1, 2).float()
    x = (x - x.mean()) / (x.max() - x.min())
    return x.to(device), torch.tensor(d.targets).to(device)
