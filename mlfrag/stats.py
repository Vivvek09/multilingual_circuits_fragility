"""Statistics: concept-clustered bootstrap, paired sign-flip permutation, Holm, OLS with cluster-robust SEs.

The resampling unit is the *concept* (a meaning shared by all languages), never the prompt: prompts of the
same concept are correlated, and language comparisons are paired within concepts.
"""
from __future__ import annotations

import numpy as np


def cluster_mean_ci(values, clusters, n_boot=2000, seed=0, alpha=0.05):
    """Mean of ``values`` with a percentile CI from resampling clusters (concepts) with replacement."""
    v = np.asarray(values, float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    uniq, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=v)
    cnts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(1) / np.maximum(cnts[draws].sum(1), 1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi), int(len(uniq))


def paired_concept_diff(a_vals, a_conc, b_vals, b_conc, n_boot=2000, n_perm=5000, seed=0):
    """Mean over shared concepts of (mean_a(concept) - mean_b(concept)); bootstrap CI and two-sided sign-flip
    permutation p-value (null: no systematic difference within concepts)."""
    def per_concept(v, c):
        d = {}
        for x, k in zip(v, c):
            if np.isfinite(x):
                d.setdefault(k, []).append(x)
        return {k: float(np.mean(x)) for k, x in d.items()}
    A, B = per_concept(a_vals, a_conc), per_concept(b_vals, b_conc)
    keys = sorted(set(A) & set(B))
    if len(keys) < 3:
        return dict(diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=len(keys))
    d = np.array([A[k] - B[k] for k in keys])
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(1))
    p = (1 + (null >= abs(d.mean()) - 1e-15).sum()) / (n_perm + 1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(diff=float(d.mean()), lo=float(lo), hi=float(hi), p=float(p), n=len(keys))


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def ols_cluster(df, formula, cluster):
    """OLS with concept-clustered SEs (statsmodels). Returns the fitted result, or None if unavailable."""
    try:
        import statsmodels.formula.api as smf
    except Exception:
        return None
    d = df.dropna(subset=[cluster])
    groups = d[cluster].astype("category").cat.codes
    try:
        return smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": groups})
    except Exception:
        return smf.ols(formula, data=d).fit()


def ratio_of_means_ci(num, den, clusters, n_boot=2000, seed=0):
    """sum(num)/sum(den) with concept-cluster bootstrap CI (robust normalised recovery)."""
    num, den, c = np.asarray(num, float), np.asarray(den, float), np.asarray(clusters)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den, c = num[ok], den[ok], c[ok]
    if len(num) == 0 or den.sum() == 0:
        return np.nan, np.nan, np.nan
    uniq, inv = np.unique(c, return_inverse=True)
    sn, sd = np.bincount(inv, weights=num), np.bincount(inv, weights=den)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sn[draws].sum(1) / np.where(sd[draws].sum(1) == 0, np.nan, sd[draws].sum(1))
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    return float(num.sum() / den.sum()), float(lo), float(hi)
