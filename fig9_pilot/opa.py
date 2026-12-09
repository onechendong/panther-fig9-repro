"""Bit-sliced outer-product accumulate as the crossbar does it (PANTHER Sec. 3.1, Fig. 3d).

Per example, delta = a * b with 16-bit signed-magnitude operands: b is streamed one bit per time step n, a is shifted left by n and cut into 4-bit chunks, chunk i going to slice i.
So slice i receives sum over n of bit_n(|b|) * chunk_i(|a| << n), with no carry between slices -- far more than one 4-bit digit of the product.
Summed over a batch this is one matrix product per (n, i): bit_n(b)^T chunk_i.

Modelling assumptions: one power-of-two scale per operand tensor; bits below the weight's LSB are summed over the batch and rounded once;
cells saturate once per batch, after accumulation, not per pulse.
"""
import torch
from torch import nn
from slicing import N


def operands(m, x, dout):
    """(a, b) rows with b.T @ a == weight gradient of Linear/Conv2d m, from its input x and output gradient dout."""
    if isinstance(m, nn.Linear):
        return x, dout
    a = nn.functional.unfold(x, m.kernel_size, m.dilation, m.padding, m.stride)  # (batch, in*k*k, positions)
    return a.transpose(1, 2).flatten(0, 1), dout.flatten(2).transpose(1, 2).flatten(0, 1)


def aligned_increments(qa, qb, shift):
    """N weight slices of the outer product * 2^shift. Bits below the weight LSB are summed over the whole batch and rounded once.

    Do not truncate each partial product instead: many small same-sign contributions then vanish.
    """
    below = torch.zeros((qb.shape[1], qa.shape[1]), dtype=torch.float32, device=qa.device)
    inc = opa_increments(qa, qb, shift, below)
    inc[0] += torch.round(below)
    return inc


def weight_increments(m, x, step_dout, frac):
    """Per-slice int32 increments of m.weight for the update sum_k outer(step_dout[k], x[k]); step_dout = -lr * output gradient."""
    a, b = operands(m, x, step_dout)
    qa, fa = to_int16(a)
    qb, fb = to_int16(b)
    return aligned_increments(qa, qb, frac - fa - fb).to(torch.int32).reshape(N, *m.weight.shape)


def to_int16(x):
    """x ~= q * 2^-f, q integer with |q| <= 32767, f chosen from the largest magnitude."""
    f = 14 - int(torch.floor(torch.log2(x.abs().max().clamp(min=1e-30))).item())
    return torch.round(x * 2.0 ** f).clamp(-32767, 32767).to(torch.int32), f


def opa_increments(qa, qb, shift, below=None):
    """Per-slice increments of sum_k outer(qb[k], qa[k]) * 2^shift, shape (N, qb columns, qa columns).

    qa (rows, in), qb (rows, out): int32 operands. Recomposed as sum_i inc[i] * 16^i it equals the exact product when shift >= 0 and nothing exceeds 32 bits.
    below: if given, accumulates (in LSB units) the part of each partial product that falls under the weight LSB.
    """
    inc = torch.zeros((N, qb.shape[1], qa.shape[1]), dtype=torch.float32, device=qa.device)
    sa, ma = torch.sign(qa), qa.abs().to(torch.int64)
    sb, mb = torch.sign(qb), qb.abs()
    for n in range(15):
        bit = (sb * ((mb >> n) & 1)).float()
        sh = n + shift
        if sh < 0 and below is not None:
            below += bit.T @ ((sa * (ma & ((1 << min(-sh, 15)) - 1))).float() * 2.0 ** sh)
        if sh + 15 <= 0 or sh >= 4 * N:
            continue  # no bits of a << sh inside the weight
        v = ma << sh if sh >= 0 else ma >> -sh
        for i in range(max(sh, 0) // 4, min((sh + 14) // 4, N - 1) + 1):
            chunk = (sa * ((v >> (4 * i)) & 15)).float()
            inc[i] += bit.T @ chunk  # integer valued and far below 2^24, so exact in float32
    return inc
