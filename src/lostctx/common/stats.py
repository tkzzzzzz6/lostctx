"""Statistical helpers for lostctx (§14.13): exact McNemar, Wilson CI, cluster bootstrap, Holm, TOST, kappa, PABAK, logit GLMM."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


def exact_mcnemar(
    b: int,
    c: int,
    *,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> dict[str, float]:
    """Exact binomial McNemar test on discordant counts (b: A=1,B=0; c: A=0,B=1)."""
    if b < 0 or c < 0:
        raise ValueError("Discordant counts b and c must be non-negative.")
    n_disc = int(b + c)
    if n_disc == 0:
        return {
            "b": 0.0,
            "c": 0.0,
            "n_discordant": 0.0,
            "p_value": 1.0,
            "odds_ratio": 1.0,
        }
    res = sp_stats.binomtest(int(b), n_disc, p=0.5, alternative=alternative)
    odds_ratio = float("inf") if c == 0 else float(b) / float(c)
    return {
        "b": float(b),
        "c": float(c),
        "n_discordant": float(n_disc),
        "p_value": float(res.pvalue),
        "odds_ratio": odds_ratio,
    }


def exact_mcnemar_from_pairs(
    y_a: Sequence[int | bool],
    y_b: Sequence[int | bool],
    *,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> dict[str, float]:
    """Compute exact McNemar test directly from paired binary indicator sequences."""
    arr_a = np.asarray(y_a, dtype=int)
    arr_b = np.asarray(y_b, dtype=int)
    if arr_a.shape != arr_b.shape:
        raise ValueError("Paired sequences y_a and y_b must have equal length.")
    b = int(np.sum((arr_a == 1) & (arr_b == 0)))
    c = int(np.sum((arr_a == 0) & (arr_b == 1)))
    return exact_mcnemar(b, c, alternative=alternative)


def wilson_ci(k: int, n: int, *, alpha: float = 0.05) -> tuple[float, float, float]:
    """Wilson score interval returning (p_hat, ci_low, ci_high)."""
    if n <= 0:
        raise ValueError("Sample size n must be positive.")
    if k < 0 or k > n:
        raise ValueError("Success count k must satisfy 0 <= k <= n.")
    z = float(sp_stats.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def cluster_bootstrap_ci(
    data: pd.DataFrame | Mapping[Any, Sequence[float]],
    *,
    cluster_col: str | None = None,
    value_col: str | None = None,
    stat_fn: Callable[[pd.DataFrame], float] | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Seed-clustered percentile bootstrap CI resampling unique clusters with replacement."""
    rng = np.random.default_rng(seed)

    if isinstance(data, Mapping):
        keys = list(data.keys())
        if not keys:
            raise ValueError("Cluster mapping must be non-empty.")
        cluster_arrays = [np.asarray(data[k], dtype=float) for k in keys]
        all_vals = np.concatenate(cluster_arrays)
        point = float(np.mean(all_vals))
        n_clusters = len(cluster_arrays)
        boots = np.empty(n_boot, dtype=float)
        for i in range(n_boot):
            idx = rng.integers(0, n_clusters, size=n_clusters)
            sample = np.concatenate([cluster_arrays[j] for j in idx])
            boots[i] = float(np.mean(sample))
    else:
        if cluster_col is None:
            raise ValueError("cluster_col is required when passing a DataFrame.")
        if stat_fn is None and value_col is None:
            raise ValueError("Either stat_fn or value_col must be provided for a DataFrame.")
        if data.empty:
            raise ValueError("Input DataFrame must be non-empty.")

        fn = stat_fn if stat_fn is not None else (lambda df_: float(df_[value_col].mean()))
        point = float(fn(data))
        grouped = [grp for _, grp in data.groupby(cluster_col, sort=True)]
        n_clusters = len(grouped)
        boots = np.empty(n_boot, dtype=float)
        for i in range(n_boot):
            idx = rng.integers(0, n_clusters, size=n_clusters)
            sub = pd.concat([grouped[j] for j in idx], ignore_index=True)
            boots[i] = float(fn(sub))

    low, high = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "se": float(np.std(boots, ddof=1)) if n_boot > 1 else 0.0,
        "n_clusters": float(n_clusters),
        "n_boot": float(n_boot),
    }


def holm_bonferroni(
    p_values: Sequence[float] | Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Step-down Holm-Bonferroni family-wise error correction."""
    is_mapping = isinstance(p_values, Mapping)
    if is_mapping:
        keys = list(p_values.keys())
        raw = [float(p_values[k]) for k in keys]
    else:
        keys = []
        raw = [float(p) for p in p_values]

    m = len(raw)
    if m == 0:
        return {"adjusted_p": {} if is_mapping else [], "rejected": {} if is_mapping else [], "alpha": alpha}

    order = np.argsort(raw, kind="mergesort")
    adj_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = (m - rank) * raw[idx]
        running_max = max(running_max, scaled)
        adj_sorted[rank] = min(1.0, running_max)

    adj = [0.0] * m
    for rank, idx in enumerate(order):
        adj[idx] = float(adj_sorted[rank])
    rej = [p <= alpha for p in adj]

    if is_mapping:
        return {
            "adjusted_p": {k: adj[i] for i, k in enumerate(keys)},
            "rejected": {k: rej[i] for i, k in enumerate(keys)},
            "alpha": alpha,
        }
    return {"adjusted_p": adj, "rejected": rej, "alpha": alpha}


def tost_equivalence(
    sample_a: Sequence[float],
    sample_b: Sequence[float] | None = None,
    *,
    low_bound: float,
    high_bound: float | None = None,
    alpha: float = 0.05,
    paired: bool = True,
) -> dict[str, Any]:
    """Two One-Sided Tests (TOST) for equivalence within (low_bound, high_bound).

    If `high_bound` is omitted, uses symmetric bounds `(-abs(low_bound), +abs(low_bound))`.
    If `sample_b` is None, treats `sample_a` as paired differences.
    """
    if high_bound is None:
        bound = abs(float(low_bound))
        lo, hi = -bound, bound
    else:
        lo, hi = float(low_bound), float(high_bound)
    if lo >= hi:
        raise ValueError("Equivalence bounds must satisfy low_bound < high_bound.")

    arr_a = np.asarray(sample_a, dtype=float)
    if sample_b is None or paired:
        diff = arr_a if sample_b is None else (arr_a - np.asarray(sample_b, dtype=float))
        n = int(diff.size)
        if n < 2:
            raise ValueError("TOST requires at least 2 observations.")
        mean_diff = float(np.mean(diff))
        se = float(np.std(diff, ddof=1) / np.sqrt(n))
        df = float(n - 1)
    else:
        arr_b = np.asarray(sample_b, dtype=float)
        n1, n2 = int(arr_a.size), int(arr_b.size)
        if n1 < 2 or n2 < 2:
            raise ValueError("Two-sample TOST requires at least 2 observations per group.")
        mean_diff = float(np.mean(arr_a) - np.mean(arr_b))
        v1 = float(np.var(arr_a, ddof=1))
        v2 = float(np.var(arr_b, ddof=1))
        se = float(np.sqrt(v1 / n1 + v2 / n2))
        num = (v1 / n1 + v2 / n2) ** 2
        den = (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
        df = float(num / den) if den > 0 else float(n1 + n2 - 2)

    if se == 0.0:
        p_lower = 0.0 if mean_diff > lo else 1.0
        p_upper = 0.0 if mean_diff < hi else 1.0
        ci_low = mean_diff
        ci_high = mean_diff
        t_lower = float("inf") if mean_diff > lo else float("-inf")
        t_upper = float("-inf") if mean_diff < hi else float("inf")
    else:
        t_lower = (mean_diff - lo) / se
        t_upper = (mean_diff - hi) / se
        p_lower = float(sp_stats.t.sf(t_lower, df))
        p_upper = float(sp_stats.t.cdf(t_upper, df))
        t_crit = float(sp_stats.t.ppf(1.0 - alpha, df))
        ci_low = mean_diff - t_crit * se
        ci_high = mean_diff + t_crit * se

    p_tost = max(p_lower, p_upper)
    return {
        "mean_diff": mean_diff,
        "se": se,
        "df": df,
        "low_bound": lo,
        "high_bound": hi,
        "t_lower": float(t_lower),
        "t_upper": float(t_upper),
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": p_tost,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "equivalent": bool(p_tost < alpha),
        "alpha": alpha,
    }


def cohens_kappa(y1: Sequence[Any], y2: Sequence[Any]) -> float:
    """Compute unweighted Cohen's kappa for two sequences of categorical ratings."""
    if len(y1) != len(y2):
        raise ValueError("Rating sequences y1 and y2 must have equal length.")
    n = len(y1)
    if n == 0:
        raise ValueError("Rating sequences must be non-empty.")

    labels = sorted(set(y1) | set(y2), key=str)
    idx = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    mat = np.zeros((k, k), dtype=float)
    for a, b in zip(y1, y2, strict=True):
        mat[idx[a], idx[b]] += 1.0

    po = float(np.trace(mat) / n)
    p1 = mat.sum(axis=1) / n
    p2 = mat.sum(axis=0) / n
    pe = float(np.dot(p1, p2))
    if np.isclose(1.0 - pe, 0.0):
        return 1.0 if np.isclose(po, 1.0) else 0.0
    return float((po - pe) / (1.0 - pe))


def pabak(
    y1: Sequence[Any],
    y2: Sequence[Any],
    *,
    n_categories: int | None = None,
) -> float:
    """Prevalence-Adjusted Bias-Adjusted Kappa (2*p_o - 1 for binary; (k*p_o - 1)/(k - 1) for k categories)."""
    if len(y1) != len(y2):
        raise ValueError("Rating sequences y1 and y2 must have equal length.")
    n = len(y1)
    if n == 0:
        raise ValueError("Rating sequences must be non-empty.")

    po = sum(1 for a, b in zip(y1, y2, strict=True) if a == b) / n
    k = n_categories if n_categories is not None else max(2, len(set(y1) | set(y2)))
    if k < 2:
        raise ValueError("n_categories must be >= 2.")
    return float((k * po - 1.0) / (k - 1.0))


def agreement_summary(
    y1: Sequence[Any],
    y2: Sequence[Any],
    *,
    n_categories: int | None = None,
) -> dict[str, float]:
    """Return raw agreement, Cohen's kappa, PABAK, and item count."""
    if len(y1) != len(y2):
        raise ValueError("Rating sequences y1 and y2 must have equal length.")
    n = len(y1)
    if n == 0:
        raise ValueError("Rating sequences must be non-empty.")
    po = sum(1 for a, b in zip(y1, y2, strict=True) if a == b) / n
    return {
        "n": float(n),
        "raw_agreement": float(po),
        "kappa": cohens_kappa(y1, y2),
        "pabak": pabak(y1, y2, n_categories=n_categories),
    }


def fit_logit_glmm(
    df: pd.DataFrame,
    *,
    outcome_col: str,
    fixed_cols: Sequence[str],
    group_col: str,
    extra_random_cols: Sequence[str] | None = None,
    method: Literal["auto", "bayes_glmm", "gee"] = "auto",
) -> dict[str, Any]:
    """Fit a binary logit mixed model (BinomialBayesMixedGLM) with clustered GEE fallback."""
    import statsmodels.api as sm
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    from statsmodels.genmod.cov_struct import Exchangeable
    from statsmodels.genmod.families import Binomial
    from statsmodels.genmod.generalized_estimating_equations import GEE

    if df.empty:
        raise ValueError("Input DataFrame for fit_logit_glmm must be non-empty.")

    work = df.copy().reset_index(drop=True)
    y = work[outcome_col].astype(float).to_numpy()
    exog = pd.get_dummies(work[list(fixed_cols)], drop_first=True, dtype=float)
    exog = sm.add_constant(exog, has_constant="add")
    fixed_names = list(exog.columns)
    n_groups = int(work[group_col].nunique())

    if method in ("auto", "bayes_glmm"):
        try:
            rand_cols = [group_col, *(extra_random_cols or [])]
            vc_blocks: list[np.ndarray] = []
            ident: list[int] = []
            for block_idx, col in enumerate(rand_cols):
                dummies = pd.get_dummies(work[col].astype(str), dtype=float).to_numpy()
                vc_blocks.append(dummies)
                ident.extend([block_idx] * dummies.shape[1])
            exog_vc = np.hstack(vc_blocks)
            model = BinomialBayesMixedGLM(y, exog.to_numpy(), exog_vc, np.asarray(ident, dtype=int))
            fit = model.fit_vb()
            fe_mean = np.asarray(fit.fe_mean, dtype=float)
            fe_sd = np.asarray(fit.fe_sd, dtype=float)
            z_vals = np.divide(fe_mean, fe_sd, out=np.zeros_like(fe_mean), where=fe_sd > 0)
            p_vals = 2.0 * sp_stats.norm.sf(np.abs(z_vals))
            if np.all(np.isfinite(fe_mean)) and np.all(np.isfinite(fe_sd)):
                return {
                    "method_used": "bayes_glmm",
                    "converged": True,
                    "n_obs": int(len(work)),
                    "n_groups": n_groups,
                    "params": {name: float(fe_mean[i]) for i, name in enumerate(fixed_names)},
                    "bse": {name: float(fe_sd[i]) for i, name in enumerate(fixed_names)},
                    "pvalues": {name: float(p_vals[i]) for i, name in enumerate(fixed_names)},
                }
            if method == "bayes_glmm":
                raise RuntimeError("BinomialBayesMixedGLM produced non-finite estimates.")
        except Exception:
            if method == "bayes_glmm":
                raise

    gee_model = GEE(
        y,
        exog,
        groups=work[group_col].astype(str),
        family=Binomial(),
        cov_struct=Exchangeable(),
    )
    gee_fit = gee_model.fit()
    return {
        "method_used": "gee",
        "converged": bool(getattr(gee_fit, "converged", True)),
        "n_obs": int(len(work)),
        "n_groups": n_groups,
        "params": {str(k): float(v) for k, v in gee_fit.params.items()},
        "bse": {str(k): float(v) for k, v in gee_fit.bse.items()},
        "pvalues": {str(k): float(v) for k, v in gee_fit.pvalues.items()},
    }
