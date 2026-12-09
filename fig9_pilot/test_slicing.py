"""Checks: exact integer behaviour on CPU, and identical results on MPS."""
import torch
from pilot import pick_device, Fixed16
from slicing import SlicedWeight, FRAC

torch.manual_seed(0)
w = torch.randn(64, 64) * 0.5
deltas = [torch.randn(64, 64) * 10.0 ** -(1 + i % 4) for i in range(200)]
scale = 1 << FRAC


def run(device, bits, crs_every):
    sw = SlicedWeight(w.to(device), bits)
    for k, d in enumerate(deltas, 1):
        sw.update(d.to(device))
        if k % crs_every == 0:
            sw.crs()
    return sw


# 1. wide slices never saturate: result equals plain integer accumulation
ref = torch.round(w * scale).to(torch.int64)
for d in deltas:
    ref += torch.round(d * scale).to(torch.int64)
for crs_every in (1, 7, 10 ** 9):
    assert torch.equal(run("cpu", 24, crs_every).integer(), ref), crs_every
print("PASS wide slices == integer accumulation (CRS every 1, 7, never)")

# 2. narrow slices saturate without CRS, and every cell stays in range
for bits in (3, 4, 5, 6):
    sw = run("cpu", bits, 10 ** 9)
    assert sw.s.min() >= sw.lo and sw.s.max() <= sw.hi
    print(f"PASS range {bits}-bit; no CRS: slice0 saturated {sw.saturated(0):.1%}")

# CRS must do work: a cell wider than a digit holds carries, CRS moves them up and keeps the value
for bits in (4, 5, 6):
    sw = SlicedWeight(w, bits)
    for _ in range(3):
        sw.update(torch.full_like(w, 3 / (1 << FRAC)))
    cells, value = sw.s.clone(), sw.integer()
    sw.crs()
    assert not torch.equal(cells, sw.s) and torch.equal(value, sw.integer()), bits
print("PASS CRS moves carries and keeps the value (4, 5, 6 bits)")

# lost update, from the definition: 15 LSB into an empty 3-bit cell (max 7) loses 8 of 15; a 4-bit cell holds it
for bits, expected in ((3, 8 / 15), (4, 0.0)):
    sw = SlicedWeight(torch.zeros(4, 4), bits)
    lost, intended = sw.update(torch.full((4, 4), -15 / (1 << FRAC)), measure=True).tolist()
    assert abs(lost / intended - expected) < 1e-6, (bits, lost, intended)
print("PASS lost-update fraction")

# 16-bit I/O, by hand: max 1.0 -> scale 2^14, so 0.3 -> 4915/16384 and 1e-6 -> 0; errors are quantized the same way
x = torch.tensor([1.0, -0.3, 1e-6], requires_grad=True)
y = Fixed16.apply(x)
y.backward(torch.tensor([1.0, -0.3, 1e-6]))
expected = torch.tensor([1.0, -4915 / 16384, 0.0])
assert torch.equal(y.detach(), expected) and torch.equal(x.grad, expected), (y, x.grad)
print("PASS 16-bit fixed point forward and backward")

# 3. GPU must match CPU bit for bit
gpu = pick_device().type
for bits in (3, 4, 5, 6, 24):
    for crs_every in (1, 16, 10 ** 9):
        a, b = run("cpu", bits, crs_every), run(gpu, bits, crs_every)
        assert torch.equal(a.s, b.s.cpu()), (bits, crs_every)
        assert torch.equal(a.integer(), b.integer().cpu()), (bits, crs_every)
        assert torch.allclose(a.value(), b.value().cpu()), (bits, crs_every)
print(f"PASS {gpu} identical to CPU")
