"""Day-level inference for score differences under temporal dependence (pre-registered, protocol §5).

The unit of inference is the date-ordered series of daily mean score
differences d_1..d_n (one value per test day, all buses and steps of the day
pooled). Consecutive days are dependent (weather, load regimes), so:

* the standard error of the mean difference is the Newey-West (Bartlett) HAC
  estimate with lag L = floor(4 (n/100)^(2/9)) (Newey & West 1987, 1994);
* the test statistic t = mean / SE_HAC is referred to Student's t with n-1
  degrees of freedom (Diebold & Mariano 1995 with the small-sample reference
  distribution of Harvey, Leybourne & Newbold 1997), two-sided;
* the 95 % interval is the percentile interval of a moving-block bootstrap of
  days (Kuensch 1989), block length round(n^(1/3)) (Hall, Horowitz & Jing
  1995), 5000 replicates, fixed seed;
* the four seasonal primary tests are Holm-adjusted (Holm 1979).

For subsets of steps (operating-condition strata) the mean difference is the
ratio sum(d)/count over the steps in the stratum; days are resampled as
blocks of (sum, count) pairs, and days without stratum steps contribute zero
to both.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from . import protocol


def hac_variance_of_mean(d, lag):
    d = np.asarray(d, float)
    n = d.size
    x = d - d.mean()
    gamma0 = float(np.dot(x, x) / n)
    total = gamma0
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1.0 - k / (lag + 1.0)
        total += 2.0 * weight * float(np.dot(x[k:], x[:-k]) / n)
    return max(total, 0.0) / n


def lag1_autocorrelation(d):
    d = np.asarray(d, float)
    if d.size < 3 or np.allclose(d, d[0]):
        return float("nan")
    x = d - d.mean()
    return float(np.dot(x[1:], x[:-1]) / np.dot(x, x))


def effective_sample_size(n, rho):
    if not np.isfinite(rho):
        return float(n)
    rho = min(max(rho, -0.99), 0.99)
    return float(n * (1.0 - rho) / (1.0 + rho))


def _block_indices(rng, n, block, replicates):
    starts_max = n - block + 1
    n_blocks = int(math.ceil(n / block))
    starts = rng.integers(0, starts_max, size=(replicates, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(replicates, -1)[:, :n]
    return idx


def block_bootstrap_mean(d, replicates=protocol.BOOTSTRAP_REPLICATES, seed=protocol.BOOTSTRAP_SEED, block=None):
    d = np.asarray(d, float)
    n = d.size
    block = protocol.block_length(n) if block is None else block
    idx = _block_indices(np.random.default_rng(seed), n, block, replicates)
    return d[idx].mean(axis=1)


def block_bootstrap_ratio(sums, counts, replicates=protocol.BOOTSTRAP_REPLICATES, seed=protocol.BOOTSTRAP_SEED):
    sums, counts = np.asarray(sums, float), np.asarray(counts, float)
    n = sums.size
    idx = _block_indices(np.random.default_rng(seed), n, protocol.block_length(n), replicates)
    num, den = sums[idx].sum(axis=1), counts[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def paired_test(d):
    """Mean of a date-ordered daily difference series with HAC SE, t_{n-1} test and block-bootstrap CI."""
    d = np.asarray(d, float)
    n = d.size
    lag = protocol.hac_lag(n)
    se = math.sqrt(hac_variance_of_mean(d, lag))
    mean = float(d.mean())
    t = mean / se if se > 0 else float("nan")
    p = float(2.0 * stats.t.sf(abs(t), df=n - 1)) if np.isfinite(t) else float("nan")
    boot = block_bootstrap_mean(d)
    rho = lag1_autocorrelation(d)
    iid_se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return {"n_days": int(n), "mean_difference": mean, "hac_se": se, "hac_lag": lag, "iid_se": iid_se,
            "t_statistic": t, "p_value": p, "ci95_low": float(np.quantile(boot, 0.025)),
            "ci95_high": float(np.quantile(boot, 0.975)), "block_length": protocol.block_length(n),
            "lag1_autocorrelation": rho, "effective_n_days": effective_sample_size(n, rho),
            "days_negative": int((d < 0).sum()), "days_positive": int((d > 0).sum())}


def stratum_test(day_sums, day_counts):
    """Ratio estimate of a stratum's mean difference with a block-bootstrap CI (no HAC test: descriptive)."""
    sums, counts = np.asarray(day_sums, float), np.asarray(day_counts, float)
    total = counts.sum()
    if total == 0:
        return {"n_steps_days": 0, "mean_difference": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    boot = block_bootstrap_ratio(sums, counts)
    boot = boot[np.isfinite(boot)]
    with_steps = counts > 0
    per_day = np.where(with_steps, sums / np.where(with_steps, counts, 1.0), np.nan)
    return {"mean_difference": float(sums.sum() / total), "ci95_low": float(np.quantile(boot, 0.025)),
            "ci95_high": float(np.quantile(boot, 0.975)), "n_days_with_steps": int(with_steps.sum()),
            "days_negative": int(np.sum(per_day[with_steps] < 0)), "days_positive": int(np.sum(per_day[with_steps] > 0))}


def holm(p_values):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    m = p.size
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted
