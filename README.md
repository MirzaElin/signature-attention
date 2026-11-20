# Signature Attention

**Indefinite Inner Products for Tied Query-Key Projections**

Mirza Niaz Zaman Elin  
November 19, 2026  
Contact: niazmirza111@gmail.com

---

## Idea

Standard attention with **tied** query and key projections induces a positive-semidefinite (PSD) score. This is not always harmless.

We show a simple retrieval task ("match *A*, exclude *B*") that **no tied PSD scorer can solve**: the two opposing ranking margins sum to a non-positive quantity.

**Signature Attention** replaces the Euclidean product with an indefinite (signature) form

```
z^T J z' = z_+^T z_+'  -  z_-^T z_-'
```

while keeping a **single shared projection**. The score stays symmetric, uses the same parameter count as ordinary tied attention, and can both attract and repel.

## Results (toy task)

Here’s what the experiment produced (reduced settings for speed: 800 steps, 2 seeds; defaults are 3000 steps / 3 seeds).

```
device=cpu  chance=0.062  seeds=2
config                  params             acc           tgt_w          excl_w     gnorm
standard                 12288   0.998+/-0.001   0.866+/-0.007   0.059+/-0.004      4.15
tied                     10240   0.485+/-0.003   0.342+/-0.020   0.345+/-0.021      4.25
diff                     16418   0.998+/-0.002   0.784+/-0.012  -0.053+/-0.006      2.91
indef_softmax@0.25       10240   0.997+/-0.000   0.846+/-0.005   0.070+/-0.000      3.24
indef_signed@0.25        10274   0.976+/-0.005   0.224+/-0.004   0.054+/-0.004      5.50
indef_softmax@0.5        10240   0.999+/-0.001   0.874+/-0.020   0.055+/-0.009      3.25
indef_signed@0.5         10274   0.996+/-0.000   0.270+/-0.001  -0.039+/-0.007      5.28
```

### Key takeaways

| Mode | Acc | Notes |
|------|-----|-------|
| **standard** | ~1.00 | Works, as expected (untied Q/K can learn any bilinear form) |
| **tied** (PSD) | **~0.49** | Fails hard — matches the theoretical PSD impossibility shown in `check_task.py` |
| **indef_softmax** | ~1.00 | Recovers full performance with the same parameter count as tied |
| **indef_signed** | ~0.98–1.00 | Also works, but puts less weight on the target and uses signed attention |
| **diff** | ~1.00 | Differential-attention baseline also solves it (at higher param cost) |

The indefinite (signature) score with a *tied* projection succeeds where pure PSD tied attention fails, exactly as the theory predicted. `indef_softmax` is particularly clean: same parameter count as tied, near-perfect accuracy, and strong attention weight on the correct item while suppressing the excluded twin.

## Quick start

```bash
pip install -r requirements.txt

cd src
python check_task.py          # numpy-only sanity checks
python run_experiment.py      # full experiment (torch)
```

## License

MIT
