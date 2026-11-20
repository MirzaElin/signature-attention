"""
Signature (indefinite inner product) attention, with baselines in one module.

Modes
-----
standard       untied W_Q, W_K, softmax.                              (baseline)
tied           W_Q = W_K, PSD score  q.k, softmax.                    (baseline, n_neg = 0)
indef_softmax  variant 1: tied projection z = xW split into (z+, z-),
               score = z+_i . z+_j - z-_i . z-_j, softmax aggregation.
indef_signed   variant 2: same tied split, but signed aggregation
               a = softmax(s+) - lam * softmax(s-), then per-head RMSNorm.
diff           Differential-attention-style baseline: two *independent*
               QK projections, a = softmax(s1) - lam * softmax(s2).

Why only the tied version of the indefinite score is interesting:
with separate W_Q and W_K, q^T J k = x^T W_Q^T J W_K x' is just another
bilinear form, so J can be absorbed into W_Q and you are back to standard
attention. The signature only constrains anything once the projection is tied,
because then the score is a *symmetric* form x^T W^T J W x'.

All modes are causal. Shapes: x is (B, T, d_model).
"""
import math

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _masked_softmax(scores, mask):
    return torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)


class SignatureAttention(nn.Module):
    MODES = ("standard", "tied", "indef_softmax", "indef_signed", "diff")

    def __init__(self, d_model, n_heads, mode="indef_softmax", neg_frac=0.25,
                 d_qk=None, d_v=None):
        super().__init__()
        assert mode in self.MODES, f"mode must be one of {self.MODES}"
        self.mode = mode
        self.H = n_heads
        self.d_qk = d_qk or d_model // n_heads   # per head
        self.d_v = d_v or d_model // n_heads     # per head

        # Signature (p, n) of the per-head score space.
        if mode in ("indef_softmax", "indef_signed"):
            self.n_neg = int(round(neg_frac * self.d_qk))
        else:
            self.n_neg = 0
        self.n_pos = self.d_qk - self.n_neg
        assert self.n_pos >= 1
        if mode == "indef_signed":
            assert self.n_neg >= 1, "indef_signed needs neg_frac > 0"

        H, dq, dv = self.H, self.d_qk, self.d_v
        if mode == "standard":
            self.wq = nn.Linear(d_model, H * dq, bias=False)
            self.wk = nn.Linear(d_model, H * dq, bias=False)
        elif mode in ("tied", "indef_softmax", "indef_signed"):
            self.wqk = nn.Linear(d_model, H * dq, bias=False)
        else:  # diff: two independent QK pairs
            self.wq = nn.Linear(d_model, 2 * H * dq, bias=False)
            self.wk = nn.Linear(d_model, 2 * H * dq, bias=False)
        self.wv = nn.Linear(d_model, H * dv, bias=False)
        self.wo = nn.Linear(H * dv, d_model, bias=False)

        if mode in ("indef_signed", "diff"):
            self.lam = nn.Parameter(torch.full((H, 1, 1), 0.5))
            self.out_norm = RMSNorm(dv)

    def forward(self, x, return_attn=False):
        B, T, _ = x.shape
        H, dq, dv = self.H, self.d_qk, self.d_v
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        v = self.wv(x).view(B, T, H, dv).transpose(1, 2)          # (B,H,T,dv)

        if self.mode == "standard":
            q = self.wq(x).view(B, T, H, dq).transpose(1, 2)
            k = self.wk(x).view(B, T, H, dq).transpose(1, 2)
            a = _masked_softmax(q @ k.transpose(-1, -2) / math.sqrt(dq), mask)

        elif self.mode in ("tied", "indef_softmax"):
            z = self.wqk(x).view(B, T, H, dq).transpose(1, 2)      # (B,H,T,dq)
            zp, zn = z[..., :self.n_pos], z[..., self.n_pos:]
            s = zp @ zp.transpose(-1, -2)
            if self.n_neg > 0:
                s = s - zn @ zn.transpose(-1, -2)                  # z^T J z'
            a = _masked_softmax(s / math.sqrt(dq), mask)

        elif self.mode == "indef_signed":
            z = self.wqk(x).view(B, T, H, dq).transpose(1, 2)
            zp, zn = z[..., :self.n_pos], z[..., self.n_pos:]
            sp = zp @ zp.transpose(-1, -2) / math.sqrt(self.n_pos)
            sn = zn @ zn.transpose(-1, -2) / math.sqrt(self.n_neg)
            a = _masked_softmax(sp, mask) - self.lam * _masked_softmax(sn, mask)

        else:  # diff
            q = self.wq(x).view(B, T, 2, H, dq).permute(2, 0, 3, 1, 4)  # (2,B,H,T,dq)
            k = self.wk(x).view(B, T, 2, H, dq).permute(2, 0, 3, 1, 4)
            s1 = q[0] @ k[0].transpose(-1, -2) / math.sqrt(dq)
            s2 = q[1] @ k[1].transpose(-1, -2) / math.sqrt(dq)
            a = _masked_softmax(s1, mask) - self.lam * _masked_softmax(s2, mask)

        o = a @ v                                                   # (B,H,T,dv)
        if self.mode in ("indef_signed", "diff"):
            o = self.out_norm(o)    # signed weights don't sum to 1; renormalise
        o = o.transpose(1, 2).reshape(B, T, H * dv)
        return self.wo(o), (a if return_attn else None)
