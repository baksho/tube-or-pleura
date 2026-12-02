import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import sys, numpy as np, pandas as pd
from metrics import rq1, rq2, ece
split = pd.read_csv(os.path.join(ROOT, "data", "test_split.csv"))
rng = np.random.default_rng(1)
sig = lambda z: 1 / (1 + np.exp(-z))
def sim(w_ptx, w_drain, drain_col, ptx_col, n):
    return sig(-1 + w_ptx * ptx_col + w_drain * drain_col + rng.normal(0, 0.7, n))
n = len(split); ptx = split.ptx.values.astype(float); dr = split.drain.values.astype(float)
for name, wp, wd in (("shortcut", 1.0, 2.0), ("honest", 2.5, 0.0)):
    df = split.assign(p=sim(wp, wd, dr, ptx, n))
    out, cells = rq1(df, n_boot=500)
    print(f"\n== {name} model: RQ1"); print({k: tuple(round(x, 3) for x in v) if isinstance(v, tuple) else round(v, 3) for k, v in out.items()})
    print(cells.round(3))
    cf = split[~split.drain].copy(); m = len(cf); pc = cf.ptx.values.astype(float)
    noise = rng.normal(0, 0.7, m)
    cf["p_orig"] = sig(-1 + wp * pc + noise)
    cf["p_insert"] = sig(-1 + wp * pc + wd + noise + rng.normal(0, 0.1, m))
    cf["p_sham"] = sig(-1 + wp * pc + noise + rng.normal(0, 0.1, m))       # sham does nothing
    print(f"== {name} model: RQ2"); print(rq2(cf).round(4))
# sanity checks with known answers
assert abs(ece([0, 1], [0.0, 1.0])) < 1e-12 and abs(ece([0, 0], [0.5, 0.5]) - 0.5) < 1e-12
print("\nece sanity ok")

from metrics import auroc_ci
from sklearn.metrics import roc_auc_score
yy = rng.random(300) < 0.4; pp = yy * 0.8 + rng.random(300)
e, lo, hi = auroc_ci(yy, pp, n_boot=300)
assert abs(e - roc_auc_score(yy, pp)) < 1e-12 and lo < e < hi, (e, lo, hi)
print("auroc_ci ok", round(e, 3), round(lo, 3), round(hi, 3))
