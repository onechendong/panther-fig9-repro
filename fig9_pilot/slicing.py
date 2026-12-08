"""Bit-sliced fixed-point weight storage with saturation and CRS (PANTHER, Sec. 3 and 6.2).

Modelling assumptions (the paper does not fully specify these):
  * 32-bit weight, FRAC fraction bits; 8 slices spaced 4 bits apart (radix 16).
  * Cell range, chosen by `cell`:
      "signed"    two's complement of `bits` bits: [-2^(bits-1), 2^(bits-1) - 1]
      "magnitude" `bits` bits of magnitude plus a sign: [-(2^bits - 1), 2^bits - 1]
  * An update is quantized, split into sign-magnitude 4-bit digits and added to the slices
    (Sec. 6.2: quantize and bit-slice the computed gradient); no carry between slices.
  * CRS recomposes the integer value and rewrites it as balanced radix-16 digits in [-8, 7].
"""
import torch

FRAC = 24
N = 8


class SlicedWeight:
    def __init__(self, w, bits, cell="signed", frac=FRAC):
        self.frac = frac
        if cell == "signed":
            self.lo, self.hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        elif cell == "magnitude":
            self.lo, self.hi = -((1 << bits) - 1), (1 << bits) - 1
        else:
            raise ValueError(cell)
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

    def update(self, delta):
        """Add a float increment, slice by slice, saturating each slice."""
        # largest float32 below 2^31, so the int32 cast cannot overflow
        d = torch.round(delta * (1 << self.frac)).clamp(-2147483520, 2147483520).to(torch.int32)
        sign, mag = torch.sign(d), torch.abs(d)
        for i in range(N):
            digit = (mag >> (4 * i)) & 15
            self.s[i] = (self.s[i] + sign * digit).clamp(self.lo, self.hi)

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
