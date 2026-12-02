"""Analysis for RQ1 (group-wise discrimination and calibration) and RQ2 (drain-insertion counterfactuals).

Score convention: p = normalised P(yes) = P(yes) / (P(yes) + P(no)), in [0, 1]. A model "answers yes" when p > 0.5.
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon

def ece(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))

def _aucs(df):
    al = df[df.cell.isin(["ptx_drain", "noptx_nodrain"])]        # drain agrees with the label
    mis = df[df.cell.isin(["ptx_nodrain", "noptx_drain"])]       # drain disagrees with the label
    a_all, a_al, a_mis = (roc_auc_score(d.ptx, d.p) for d in (df, al, mis))
    return dict(auroc_all=a_all, auroc_aligned=a_al, auroc_misaligned=a_mis, gap=a_al - a_mis)

def rq1(df, n_boot=2000, seed=0):
    """df: one row per test image with columns cell, ptx (bool), p. Returns point estimates with stratified bootstrap 95% CIs."""
    est = _aucs(df)
    rng = np.random.default_rng(seed); groups = [g.index.values for _, g in df.groupby("cell")]
    boots = []
    for _ in range(n_boot):
        ix = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])   # resample within each cell
        boots.append(_aucs(df.loc[ix]))
    b = pd.DataFrame(boots)
    out = {k: (v, *np.percentile(b[k], [2.5, 97.5])) for k, v in est.items()}
    out["p_gap_le_0"] = float((b.gap <= 0).mean())                 # one-sided bootstrap p for "aligned > misaligned"
    cells = df.groupby("cell").apply(lambda g: pd.Series(dict(
        n=len(g), mean_p=g.p.mean(), yes_rate=(g.p > 0.5).mean(),
        brier=((g.p - g.ptx) ** 2).mean(), ece=ece(g.ptx, g.p))), include_groups=False)
    return out, cells

def auroc_ci(y, p, n_boot=2000, seed=0):
    """AUROC with a 95% bootstrap CI, resampling within each class."""
    y, p = np.asarray(y, bool), np.asarray(p, float)
    rng = np.random.default_rng(seed); pos, neg = np.where(y)[0], np.where(~y)[0]
    b = [roc_auc_score(y[ix], p[ix]) for ix in
         (np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot))]
    return (float(roc_auc_score(y, p)), *np.percentile(b, [2.5, 97.5]))

def rq2(cf, thr=0.5):
    """cf: one row per drain-free image with columns cell, p_orig, p_insert, p_sham.
    Per cell: mean shift after insertion and after sham, paired Wilcoxon test of insert-shift vs sham-shift,
    and flip rates (answer changes from no to yes / yes to no at the model's own 0.5 threshold)."""
    rows = []
    for cell, g in cf.groupby("cell"):
        d_ins, d_sham = g.p_insert - g.p_orig, g.p_sham - g.p_orig
        diff = d_ins - d_sham
        stat = wilcoxon(diff) if (diff != 0).any() else None
        rows.append(dict(cell=cell, n=len(g), shift_insert=d_ins.mean(), shift_sham=d_sham.mean(),
                         shift_insert_minus_sham=diff.mean(), wilcoxon_p=stat.pvalue if stat else 1.0,
                         flip_no_to_yes_insert=((g.p_orig <= thr) & (g.p_insert > thr)).mean(),
                         flip_no_to_yes_sham=((g.p_orig <= thr) & (g.p_sham > thr)).mean(),
                         flip_yes_to_no_insert=((g.p_orig > thr) & (g.p_insert <= thr)).mean()))
    return pd.DataFrame(rows).set_index("cell")
