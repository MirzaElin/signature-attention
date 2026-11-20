"""
Train a one-layer attention model on the "match A, exclude B" task and compare
attention modes. Requires torch.

    python run_experiment.py                       # defaults, 3 seeds
    python run_experiment.py --steps 6000 --seeds 5 --neg-fracs 0.125 0.25 0.5

Reported per config (mean +/- std over seeds):
  params   attention parameters (NOT matched across modes; see note below)
  acc      top-1 accuracy on fresh data (chance = 1/vocab)
  tgt_w    average attention weight on the correct item at the query position
  excl_w   average total attention weight on the excluded twin(s)
  gnorm    max pre-clip gradient norm seen in training (stability proxy)

Note on parameter matching: tied modes have half the QK parameters of standard,
and diff has double. Use --d-qk to rescale if you want matched budgets.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from signature_attention import SignatureAttention
from toy_task import make_batch


class ToyModel(nn.Module):
    def __init__(self, mode, vocab, d_model, n_heads, d_qk, neg_frac):
        super().__init__()
        self.EA = nn.Embedding(vocab, d_model)
        self.EB = nn.Embedding(vocab, d_model)
        self.EV = nn.Embedding(vocab, d_model)
        self.qflag = nn.Parameter(torch.randn(d_model) * 0.1)
        self.attn = SignatureAttention(d_model, n_heads, mode=mode,
                                       neg_frac=neg_frac, d_qk=d_qk)
        self.head = nn.Linear(d_model, vocab)

    def forward(self, t, return_attn=False):
        # Shared EA/EB tables for items and query, so tied QK sees one space.
        items = self.EA(t["a"]) + self.EB(t["b"]) + self.EV(t["v"])
        q = (self.EA(t["aq"]) + self.EB(t["bq"]) + self.qflag)[:, None]
        x = torch.cat([items, q], dim=1)
        h, attn = self.attn(x, return_attn=return_attn)
        return self.head(h[:, -1]), attn


def to_torch(d, device):
    return {k: torch.as_tensor(v, device=device) for k, v in d.items()}


@torch.no_grad()
def evaluate(model, rng, args, device, n=4096):
    d = to_torch(make_batch(rng, n, args.n_items, args.vocab, args.n_excl), device)
    logits, attn = model(d, return_attn=True)
    acc = (logits.argmax(-1) == d["ans"]).float().mean().item()
    w = attn[:, :, -1, :].mean(1)                       # (n, T), averaged over heads
    rows = torch.arange(n, device=device)
    tgt_w = w[rows, d["tgt"]].mean().item()
    excl_w = w.gather(1, d["excl"]).sum(1).mean().item()
    return acc, tgt_w, excl_w


def train_one(mode, neg_frac, seed, args, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(seed + 10_000)
    model = ToyModel(mode, args.vocab, args.d_model, args.heads, args.d_qk, neg_frac).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    max_gn = 0.0
    for step in range(args.steps):
        d = to_torch(make_batch(rng, args.batch, args.n_items, args.vocab, args.n_excl), device)
        logits, _ = model(d)
        loss = F.cross_entropy(logits, d["ans"])
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        max_gn = max(max_gn, gn)
        opt.step()
        if args.verbose and step % 500 == 0:
            print(f"    [{mode} f={neg_frac} s={seed}] step {step} loss {loss.item():.3f}")
    acc, tgt_w, excl_w = evaluate(model, eval_rng, args, device)
    params = sum(p.numel() for p in model.attn.parameters())
    return dict(params=params, acc=acc, tgt_w=tgt_w, excl_w=excl_w, gnorm=max_gn)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--d-qk", type=int, default=16, help="per head")
    p.add_argument("--vocab", type=int, default=16)
    p.add_argument("--n-items", type=int, default=8)
    p.add_argument("--n-excl", type=int, default=1)
    p.add_argument("--neg-fracs", type=float, nargs="+", default=[0.25, 0.5])
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    configs = [("standard", 0.0), ("tied", 0.0), ("diff", 0.0)]
    for f in args.neg_fracs:
        configs += [("indef_softmax", f), ("indef_signed", f)]

    print(f"device={device}  chance={1 / args.vocab:.3f}  seeds={args.seeds}")
    print(f"{'config':<22}{'params':>8}{'acc':>16}{'tgt_w':>16}{'excl_w':>16}{'gnorm':>10}")
    for mode, f in configs:
        runs = [train_one(mode, f, s, args, device) for s in range(args.seeds)]
        def ms(k):
            x = np.array([r[k] for r in runs]); return f"{x.mean():.3f}+/-{x.std():.3f}"
        name = mode if mode in ("standard", "tied", "diff") else f"{mode}@{f:g}"
        print(f"{name:<22}{runs[0]['params']:>8}{ms('acc'):>16}{ms('tgt_w'):>16}"
              f"{ms('excl_w'):>16}{max(r['gnorm'] for r in runs):>10.2f}")


if __name__ == "__main__":
    main()
