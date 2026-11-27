"""Full-float64 diagnostic for the one-token, ungated SISO and MIMO checks.

Adapted from state-spaces/mamba at e9594ce1c732d97440f0332fdc43170a2294dbfa,
tests/ops/triton/test_mamba3_siso.py and tests/ops/tilelang/test_mamba3_mimo.py.
Copyright (c) 2025, Dao AI Lab, Goombalab. Apache-2.0 (LICENSES/Apache-2.0.txt).
The unchanged upstream functions are in ref_mamba3.py. This implementation
keeps the incoming SSM state and all arithmetic in float64 across steps.
"""
import math

import torch


def rotate(tensor, cos, sin):
    # Only the leading pairs have angles. The remaining channels pass through.
    width = 2 * cos.shape[-1]
    even, odd = tensor[..., :width:2], tensor[..., 1:width:2]
    pairs = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return torch.cat((pairs.flatten(-2), tensor[..., width:]), dim=-1)


def full_f64_step(rank, state, q, k, x, adt, dt, trap, angles, d, qb, kb, mv, mo):
    inputs = (q, k, x, adt, dt, trap, angles, d, qb, kb, mv, mo)
    if any(t.dtype != torch.float64 for t in (*state, *inputs)):
        raise ValueError("full_f64_step requires float64 inputs and states")
    angle, ssm, previous_k, previous_v = state
    if rank == 1:
        angle = angle + (angles.tanh() * math.pi) * dt[:, None]
        angle = angle - math.tau * torch.floor(angle / math.tau)
        v = x[:, None, :]
    else:
        angle = angle + angles.tanh() * dt[:, None] * math.pi
        v = x[:, None, :] * mv

    heads_per_group = x.shape[0] // q.shape[0]
    cos, sin = angle.cos()[:, None, :], angle.sin()[:, None, :]
    q = rotate(q.repeat_interleave(heads_per_group, dim=0) + qb, cos, sin)
    k = rotate(k.repeat_interleave(heads_per_group, dim=0) + kb, cos, sin)

    trap = trap.sigmoid()
    alpha = adt.exp()
    beta = (1 - trap) * dt * alpha
    gamma = trap * dt
    previous_kv = torch.einsum("hrn,hrp->hpn", previous_k, previous_v)
    current_kv = torch.einsum("hrn,hrp->hpn", k, v)
    ssm = alpha[:, None, None] * ssm + beta[:, None, None] * previous_kv
    ssm = ssm + gamma[:, None, None] * current_kv
    y = torch.einsum("hpn,hrn->hrp", ssm, q) + d[:, None, None] * v
    out = y[:, 0] if rank == 1 else torch.einsum("hrp,hrp->hp", y, mo)
    return out, (angle, ssm, k, v)
