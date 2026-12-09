"""OPA increments against exact integer arithmetic (CPU)."""
import torch
from torch import nn
from opa import opa_increments, operands, aligned_increments

torch.manual_seed(0)
qa = torch.randint(-32767, 32768, (5, 7), dtype=torch.int32)
qb = torch.randint(-32767, 32768, (5, 3), dtype=torch.int32)
exact = qb.to(torch.int64).T @ qa.to(torch.int64)
weights = torch.tensor([16 ** i for i in range(8)], dtype=torch.int64)

# 1. recomposing the slices gives the exact outer product, with and without a left shift
for shift in (0, 1):
    inc = opa_increments(qa, qb, shift).to(torch.int64)
    assert torch.equal((inc * weights[:, None, None]).sum(0), exact * 2 ** shift), shift
print("PASS recomposed OPA equals exact outer product")

# 2. by hand: a = b = 15 -> bits n = 0..3 of b; 15 << n splits into (15,0) (14,1) (12,3) (8,7), so slice 0 gets 49 and slice 1 gets 11; 49 + 11 * 16 = 225
inc = opa_increments(torch.tensor([[15]], dtype=torch.int32), torch.tensor([[15]], dtype=torch.int32), 0)
assert inc[:, 0, 0].tolist() == [49, 11, 0, 0, 0, 0, 0, 0], inc[:, 0, 0]
print("PASS slice 0 receives more than one 4-bit digit")

# 3. the rows used for OPA reproduce autograd's weight gradient
for m, x in ((nn.Linear(6, 4), torch.randn(3, 6)), (nn.Conv2d(2, 5, 3, padding=1), torch.randn(3, 2, 4, 4))):
    out = m(x)
    dout, grad = torch.autograd.grad(out.square().sum(), (out, m.weight))
    a, b = operands(m, x, dout)
    assert torch.allclose((b.T @ a).reshape_as(grad), grad, rtol=1e-4, atol=1e-4), type(m).__name__
print("PASS operands reproduce the weight gradient (Linear, Conv2d)")

# 4. product below the weight LSB: the slices recompose to the exact product rounded once, not to a sum of truncated pieces
sa, sb = torch.randint(-127, 128, (40, 7), dtype=torch.int32), torch.randint(-127, 128, (40, 3), dtype=torch.int32)
exact = sb.to(torch.int64).T @ sa.to(torch.int64)
for shift in (-3, -9):
    inc = aligned_increments(sa, sb, shift).to(torch.int64)
    error = (inc * weights[:, None, None]).sum(0).double() - exact.double() * 2.0 ** shift
    assert error.abs().max() <= 0.5, (shift, error.abs().max())
print("PASS bits below the LSB are rounded once")
