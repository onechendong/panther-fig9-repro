"""author.GradientFilter (int8 cells) vs a frozen copy of the int32/int64 version it replaced: must agree bit for bit.
usage: python test_author_equiv.py   (CPU, plus CUDA or MPS when present)
"""
import torch
from author import N, GradientFilter


class Reference:
    """Pre-optimisation GradientFilter, verbatim except the class name. Do not edit: it is the oracle."""

    def __init__(self, w, bits, digit=2, balanced=False):
        self.digit, self.top, self.balanced = digit, (1 << N * digit) - 1, balanced
        self.offset = sum((1 << digit - 1) << digit * i for i in range(N))
        self.half = self.top - self.offset
        self.lo, self.hi = -(1 << bits - 1), (1 << bits - 1) - 1
        self.step = torch.ones((), device=w.device)
        self.s = torch.zeros((N, *w.shape), dtype=torch.int32, device=w.device)
        self.crs(w)

    def _digits(self, v):
        return torch.stack([(v >> self.digit * i) & ((1 << self.digit) - 1) for i in range(N)])

    def crs(self, w):
        low, high = w.detach().min(), w.detach().max()
        flat = high == low
        low, high = torch.where(flat, low - 1, low), torch.where(flat, high + 1, high)
        if self.balanced:
            self.step = (high - low) / (2 * self.half)
            v = torch.round((w.detach() - (low + high) / 2) / self.step).to(torch.int64).clamp(-self.half, self.half)
            self.s = (self._digits(v + self.offset) - (1 << self.digit - 1)).to(torch.int32)
            return
        self.step = (high - low) / self.top
        v = torch.round((w.detach() - low) / self.step).to(torch.int64).clamp(0, self.top)
        self.s = self._digits(v).to(torch.int32)

    def apply(self, g, measure=False):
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
        return ((self.s == self.lo) | (self.s == self.hi)).flatten(1).float().mean(1)


def same(a, b):
    """Bitwise equality, NaN-safe: compare the raw bits of float tensors."""
    if a.dtype.is_floating_point:
        return a.dtype == b.dtype and torch.equal(a.view(torch.int32), b.view(torch.int32))
    return torch.equal(a.to(torch.int64), b.to(torch.int64))


def run(dev, steps=300):
    g = torch.Generator().manual_seed(1)
    shapes = [(64, 3, 3, 3), (4096,), (300, 200), (7,)]
    cases = [(b, 2, False) for b in (3, 4, 5, 6)] + [(b, 4, False) for b in (3, 5)] + [(4, 4, True), (2, 2, True)]
    for bits, digit, bal in cases:
        for shape in shapes:
            w = (torch.randn(shape, generator=g) * 0.1).to(dev)
            if shape == (7,):
                w = torch.zeros(shape, device=dev)  # constant tensor branch
            ref, new = Reference(w, bits, digit, bal), GradientFilter(w, bits, digit, bal)
            assert same(ref.s, new.s) and same(ref.step, new.step), (bits, digit, bal, shape, "write")
            for t in range(1, steps + 1):
                # scales from below half a step to beyond the 16-bit clip, so cells fill, saturate and drain
                scale = 10.0 ** float(torch.empty(()).uniform_(-6, 0, generator=g))
                grad = (torch.randn(shape, generator=g) * scale).to(dev)
                if t % 50 == 0:
                    grad[(0,) * len(shape)] = float("nan")  # NaN takes the negative-sign branch in both
                measure = t % 3 == 0
                (o1, m1), (o2, m2) = ref.apply(grad, measure), new.apply(grad, measure)
                assert same(o1, o2) and same(ref.s, new.s), (bits, digit, bal, shape, t, "apply")
                if measure:
                    assert same(m1, m2) and same(ref.saturated(), new.saturated()), (bits, digit, bal, shape, t, "measure")
                if t % 37 == 0:
                    w = w + (torch.randn(shape, generator=g) * 0.01).to(dev)
                    ref.crs(w), new.crs(w)
                    assert same(ref.s, new.s) and same(ref.step, new.step), (bits, digit, bal, shape, t, "crs")
            assert new.s.dtype == torch.int8
    print(f"PASS {dev}: {len(cases)} configs x {len(shapes)} shapes x {steps} steps bit-identical (out, cells, lost, saturation, CRS)")


run(torch.device("cpu"))
if torch.cuda.is_available():
    run(torch.device("cuda"))
elif torch.backends.mps.is_available():
    run(torch.device("mps"))
