"""Hand-derived checks of author.GradientFilter. usage: python test_author.py"""
import torch
from author import N, GradientFilter

# weights spanning 0..65535 give step 1: element 0 stores 0 (all digits 0), element 1 stores 65535 (all digits 3)
W = torch.tensor([0.0, 65535.0])


def digits(f, k):
    return f.s[:, k].tolist()


f = GradientFilter(W, 3)  # cells -4..3
assert f.step.item() == 1 and digits(f, 0) == [0] * N and digits(f, 1) == [3] * N
print("PASS write: step from weight range, 2-bit digits")

# 5 = 1 + 1*4. element 0 has room; element 1 is already at 3, so both digits are rejected
out, (lost, intended) = f.apply(torch.tensor([5.0, 5.0]), measure=True)
assert out.tolist() == [5, 0] and (lost.item(), intended.item()) == (5, 10)
assert digits(f, 0)[:3] == [1, 1, 0] and digits(f, 1) == [3] * N
assert f.saturated().tolist() == [0.5] * N
print("PASS 3 bits: full cells reject same-sign gradient")

out, _ = f.apply(torch.tensor([-5.0, -5.0]))
assert out.tolist() == [-5, -5] and digits(f, 1)[:3] == [2, 2, 3]
print("PASS opposite sign always fits")

f = GradientFilter(W, 4)  # cells -8..7
assert f.apply(torch.tensor([5.0, 5.0]))[0].tolist() == [5, 5]
print("PASS 4 bits: one more bit gives headroom")

f = GradientFilter(W, 6)
out, _ = f.apply(torch.tensor([0.4, 1e9]))
assert out.tolist() == [0, 65535]
print("PASS below half a step vanishes, magnitude clips at 16 bits")

f.crs(W)
assert digits(f, 1) == [3] * N and digits(f, 0) == [0] * N
print("PASS carry resolution rewrites from the weights")

z = GradientFilter(torch.zeros(3), 4)  # constant tensor: range -1..1
assert abs(z.step.item() - 2 / 65535) < 1e-9 and z.apply(torch.full((3,), 2 / 65535))[0].gt(0).all()
print("PASS zero bias tensor gets a usable step")

if torch.cuda.is_available() or torch.backends.mps.is_available():
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
    torch.manual_seed(0)
    w = torch.randn(50, 40) * 0.1
    a, b = GradientFilter(w, 4), GradientFilter(w.to(dev), 4)
    for _ in range(20):
        g = torch.randn(50, 40) * 0.003
        oa, ob = a.apply(g)[0], b.apply(g.to(dev))[0]
        assert torch.equal(a.s, b.s.cpu()) and torch.allclose(oa, ob.cpu(), rtol=1e-5)
    print("PASS GPU matches CPU")
