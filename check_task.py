"""
Numpy-only sanity checks (no torch needed).

1. Generator invariants: exactly one valid target, excluded twins present, etc.
2. Closed-form solution: with one-hot embeddings and a tied *indefinite* form
   J = diag(+I_A, -I_B), the score  x_q^T J x_k = [a match] - [b match]
   ranks the target strictly first on every example.
3. PSD impossibility (idealised one-hot setting, value dims ignored):
   take the query q=(a,b1), the excluded twin (a,b1) and the target (a,b2).
   Ranking target above twin needs  (e_a+f_b1)^T M (f_b2-f_b1) > 0.
   Swap b1<->b2 for the reverse case. The two margins sum to  -d^T M d,
   d = f_b2 - f_b1, which is <= 0 whenever M is PSD. So a PSD tied scorer can
   win at most one of the two directions for every pair (b1, b2).
"""
import numpy as np

from toy_task import make_batch


def onehot_embed(a, b, nA, nB):
    X = np.zeros(a.shape + (nA + nB,))
    idx = tuple(np.indices(a.shape))
    X[idx + (a,)] = 1.0
    X[idx + (nA + b,)] = 1.0
    return X


def check_generator(vocab=16):
    rng = np.random.default_rng(0)
    d = make_batch(rng, 5000, n_items=8, vocab=vocab, n_excl=2)
    B = len(d["ans"]); rows = np.arange(B)
    valid = (d["a"] == d["aq"][:, None]) & (d["b"] != d["bq"][:, None])
    assert (valid.sum(1) == 1).all()
    assert (valid.argmax(1) == d["tgt"]).all()
    assert (d["v"][rows, d["tgt"]] == d["ans"]).all()
    twin = (d["a"] == d["aq"][:, None]) & (d["b"] == d["bq"][:, None])
    assert (twin.sum(1) == 2).all()
    for j in range(2):
        e = d["excl"][:, j]
        assert twin[rows, e].all() and (d["v"][rows, e] != d["ans"]).all()
    print("1. generator invariants OK")


def strict_accuracy(M, vocab=16):
    rng = np.random.default_rng(1)
    d = make_batch(rng, 5000, n_items=8, vocab=vocab, n_excl=1)
    B = len(d["ans"]); rows = np.arange(B)
    Xk = onehot_embed(d["a"], d["b"], vocab, vocab)                       # (B,n,D)
    Xq = onehot_embed(d["aq"][:, None], d["bq"][:, None], vocab, vocab)[:, 0]
    s = np.einsum("bd,de,bne->bn", Xq, M, Xk)
    t = s[rows, d["tgt"]]
    s_other = s.copy(); s_other[rows, d["tgt"]] = -np.inf
    return float((t > s_other.max(1)).mean())


def margins(M, nA, nB):
    E = np.eye(nA + nB)
    out = []
    for a in range(nA):
        for b1 in range(nB):
            for b2 in range(nB):
                if b1 != b2:
                    xq = E[a] + E[nA + b1]
                    d = E[nA + b2] - E[nA + b1]
                    out.append(xq @ M @ d)
    return np.array(out)


if __name__ == "__main__":
    V = 16
    check_generator(V)

    J = np.diag([1.0] * V + [-1.0] * V)
    print(f"2. tied indefinite J, strict top-1 accuracy: {strict_accuracy(J, V):.3f}")

    rng = np.random.default_rng(2)
    worst = -np.inf
    for _ in range(20):
        G = rng.normal(size=(2 * V, 2 * V))
        M = G @ G.T                                    # random PSD
        m = margins(M, V, V)
        # pair sum identity: margin(b1,b2) + margin(b2,b1) = -d^T M d <= 0
        n = len(m)
        frac_pos = float((m > 0).mean())
        worst = max(worst, frac_pos)
    print(f"3. random PSD M: max fraction of (a,b1,b2) cases with target ranked above twin"
          f" = {worst:.3f}  (bound: 0.5)")
    assert worst <= 0.5 + 1e-9

    G = rng.normal(size=(2 * V, 2 * V)); M = (G + G.T) / 2   # random indefinite
    print(f"   random indefinite M, same fraction: {(margins(M, V, V) > 0).mean():.3f}")
    print(f"   J margins: min={margins(J, V, V).min():.2f}")
