"""Bit-sliced fixed-point weight storage with saturation and CRS (PANTHER, Sec. 3 and 6.2).

Modelling assumptions (the paper does not fully specify these):
  * 32-bit weight, FRAC fraction bits; 8 slices spaced 4 bits apart (radix 16).
  * Cell range: `bits` bits of magnitude plus a sign, [-(2^bits - 1), 2^bits - 1].
    Do not narrow to [-2^(bits-1), 2^(bits-1) - 1]: at 4 bits that equals the digit range CRS writes, so a cell has no room for a carry and CRS becomes a no-op.
  * An update is quantized, split into sign-magnitude 4-bit digits and added to the slices
    (Sec. 6.2: quantize and bit-slice the computed gradient); no carry between slices.
  * CRS recomposes the integer value and rewrites it as balanced radix-16 digits in [-8, 7].
"""
import torch

FRAC = 16
N = 8


class SlicedWeight:
    def __init__(self, w, bits, frac=FRAC):
        self.frac = frac
        self.lo, self.hi = -((1 << bits) - 1), (1 << bits) - 1
        q = torch.round(w.detach() * (1 << frac)).to(torch.int32)
        self.s = self._digits(q.to(torch.int64))

    def _digits(self, v):
        out = []
        for i in range(N):
            if i < N - 1:
                r = ((v + 8) & 15) - 8
                v = (v - r) >> 4
            else:
                r = v
            out.append(r.clamp(self.lo, self.hi).to(torch.int32))
        return torch.stack(out)

    def update(self, delta, measure=False):
        """Add a float increment, slice by slice, saturating each slice.

        measure: return (lost, intended), summed magnitudes in LSB units; lost = part of the increment clipped away.
        """
        # largest float32 below 2^31, so the int32 cast cannot overflow
        d = torch.round(delta * (1 << self.frac)).clamp(-2147483520, 2147483520).to(torch.int32)
        sign, mag = torch.sign(d), torch.abs(d)
        return self.add((sign * ((mag >> (4 * i)) & 15) for i in range(N)), measure)

    def add(self, increments, measure=False):
        """Add N per-slice integer increments, saturating each slice; measure as in update()."""
        lost = intended = 0.0
        for i, inc in enumerate(increments):
            raw = self.s[i] + inc
            self.s[i] = raw.clamp(self.lo, self.hi)
            if measure:
                lost = lost + (raw - self.s[i]).abs().float().sum() * 16.0 ** i
                intended = intended + inc.abs().float().sum() * 16.0 ** i
        if measure:
            return torch.stack([lost, intended])

    def integer(self):
        v = torch.zeros(self.s.shape[1:], dtype=torch.int64, device=self.s.device)
        for i in range(N):
            v = v + (self.s[i].to(torch.int64) << (4 * i))
        return v

    def value(self):
        """Float view used by the forward/backward pass."""
        v = torch.zeros(self.s.shape[1:], dtype=torch.float32, device=self.s.device)
        for i in range(N - 1, -1, -1):
            v = v + self.s[i].to(torch.float32) * (16.0 ** i / (1 << self.frac))
        return v

    def crs(self):
        self.s = self._digits(self.integer())

    def saturated(self, i):
        return ((self.s[i] == self.lo) | (self.s[i] == self.hi)).float().mean()
