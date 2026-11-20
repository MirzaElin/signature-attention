"""
Toy "match A, exclude B" retrieval task (numpy only).

Each example is n_items items (a, b, v) followed by a query (a_q, b_q).
Answer: the v of the unique item with a == a_q AND b != b_q.

Distractors
  * n_excl "excluded" items with a == a_q and b == b_q (value differs from answer):
    the query's twin. Similar-to-A, but also similar-to-B, so it must be rejected.
  * the remaining items have a != a_q; half of them have b == b_q for extra pressure.

Why this task: the score needs  +[a matches] - [b matches]. That is a signed
interaction between query and key, in a symmetric form once QK are tied.
See check_task.py for why a tied PSD scorer cannot rank the target above the
excluded twin in both directions.
"""
import numpy as np


def make_batch(rng, B, n_items=8, vocab=16, n_excl=1):
    nA = nB = nV = vocab
    assert 1 + n_excl <= n_items
    n_other = n_items - 1 - n_excl

    aq = rng.integers(0, nA, B)
    bq = rng.integers(0, nB, B)
    vt = rng.integers(0, nV, B)

    # Build in role order: [target, excluded..., others...]
    ra = np.empty((B, n_items), np.int64)
    rb = np.empty((B, n_items), np.int64)
    rv = np.empty((B, n_items), np.int64)

    ra[:, :1 + n_excl] = aq[:, None]
    ra[:, 1 + n_excl:] = (aq[:, None] + 1 + rng.integers(0, nA - 1, (B, n_other))) % nA

    rb[:, 0] = (bq + 1 + rng.integers(0, nB - 1, B)) % nB          # b != b_q
    rb[:, 1:1 + n_excl] = bq[:, None]                              # b == b_q
    other_b = rng.integers(0, nB, (B, n_other))
    rb[:, 1 + n_excl:] = np.where(rng.random((B, n_other)) < 0.5, bq[:, None], other_b)

    rv[:, 0] = vt
    rv[:, 1:1 + n_excl] = (vt[:, None] + 1 + rng.integers(0, nV - 1, (B, n_excl))) % nV
    rv[:, 1 + n_excl:] = rng.integers(0, nV, (B, n_other))

    # Shuffle roles into positions: perm[:, r] = position of role r.
    perm = rng.permuted(np.tile(np.arange(n_items), (B, 1)), axis=1)
    rows = np.arange(B)[:, None]
    a = np.empty_like(ra); a[rows, perm] = ra
    b = np.empty_like(rb); b[rows, perm] = rb
    v = np.empty_like(rv); v[rows, perm] = rv

    return dict(a=a, b=b, v=v, aq=aq, bq=bq, ans=vt,
                tgt=perm[:, 0], excl=perm[:, 1:1 + n_excl])
