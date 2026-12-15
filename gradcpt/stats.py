"""
Aggregation (parcel -> network, time window, in-vs-out of the zone) and group statistics
(DerSimonian-Laird random-effects mean, bootstrap CIs, sign-flip permutation nulls).
"""
import numpy as np
import scipy.stats as stats
import xarray as xr

from .networks import network_labels


def to_network_map(da, split_hemi=False):
    """Mean over the parcels of each network (or network+hemisphere)."""
    da = da.copy()
    da['parcel'] = network_labels(da.parcel.values, split_hemi)
    return da.groupby('parcel').mean('parcel')


def to_network_map_var(da, split_hemi=False):
    """Variance of that mean: sum(var) / k^2 over the k parcels (parcels treated as independent)."""
    da = da.copy()
    da['parcel'] = network_labels(da.parcel.values, split_hemi)
    return da.groupby('parcel').sum('parcel') / da.groupby('parcel').count() ** 2


def to_networks(ts, var, labels):
    """
    Parcel -> network for a (hrf, variance) pair, dequantified, dim renamed to 'network'.

    A subject with no trials of a type is NaN in every parcel and stays NaN (0/0).
    """
    ts  = ts.assign_coords({'parcel': labels}).groupby('parcel')
    var = var.assign_coords({'parcel': labels}).groupby('parcel')
    hrf = ts.mean('parcel').real.pint.dequantify()
    v   = (var.sum('parcel', skipna=True) / var.count() ** 2).real.pint.dequantify()
    return hrf.rename({'parcel': 'network'}), v.rename({'parcel': 'network'})


def window_magnitude(ts, var, t_win):
    """
    Mean over a time window and the variance of that mean (sum(var)/n^2).

    The variance sum does not skip NaN: a subject with no trials of a type is NaN
    at every time point and must stay NaN, not become 0 (xarray's default skipna
    sum of an all-NaN slice is 0, which would turn it into an infinitely precise
    subject).
    """
    sel = dict(time=slice(t_win[0], t_win[1]))
    n_time = ts.sel(**sel).sizes['time']
    return ts.sel(**sel).mean('time'), var.sel(**sel).sum('time', skipna=False) / n_time ** 2


def in_vs_out_diff(hrf, var, cov, t_win, out='mnt-correct-out', in_='mnt-correct-in'):
    """Per-subject out-minus-in window magnitude and its variance (var_out + var_in - 2 cov)."""
    hrf_mag, var_mag = window_magnitude(hrf, var, t_win)
    _, cov_mag = window_magnitude(cov, cov, t_win)
    diff_mag = hrf_mag.sel(trial_type=out) - hrf_mag.sel(trial_type=in_)
    diff_var = var_mag.sel(trial_type=out) + var_mag.sel(trial_type=in_) - 2 * cov_mag
    return diff_mag, diff_var


def dequantify(da):
    da = da.pint.dequantify() if getattr(da.pint, 'units', None) is not None else da
    return da.real


def weighted_group_average(data_xr, mse_xr, dim='subj'):
    """
    DerSimonian-Laird random-effects group average, NaN-aware (xarray).

    Returns mean, t-statistic, variance of the mean, tau. The
    1e-10 floor on non-positive / infinite weights, and tau collapsed over 'time'
    (sum / n_time^2) when the input has a time dimension - except that a subject
    that is NaN in the data or the variance for an element is excluded from that
    element's estimate and from its N, instead of entering the weight sums.

    For a per-time-point tau (HRF time courses) use `group_mean` / `dl_weighted_mean`.
    """
    x = dequantify(data_xr)
    v = dequantify(mse_xr)
    ok = x.notnull() & v.notnull()
    x = x.where(ok)

    w = (1.0 / v).where(ok)
    w = w.where(~np.isinf(w), 1e-10)
    w = w.where(~(w <= 0), 1e-10)          # keeps NaN (excluded) as NaN

    sw   = w.sum(dim)
    mu_1 = (x * w).sum(dim) / sw
    Q    = (w * (x - mu_1) ** 2).sum(dim)
    C    = sw - (w ** 2).sum(dim) / sw
    N    = ok.sum(dim)
    tau  = ((Q - (N - 1)) / C).clip(min=0)
    if 'time' in tau.dims:
        tau = tau.sum('time') / tau.sizes['time'] ** 2

    w_2  = (1.0 / (tau + v)).where(ok)
    mu_2 = (w_2 * x).sum(dim) / w_2.sum(dim)
    V    = 1.0 / w_2.sum(dim)
    return mu_2, mu_2 / np.sqrt(V), V, tau


def dl_weighted_mean(x, var, axis=0):
    """
    DerSimonian-Laird random-effects weighted mean over `axis` (numpy).

    Within-subject variance `var` sets the fixed-effect weights; the between-subject
    variance tau is estimated from the heterogeneity Q and added to every subject's
    variance for the final weights. Subjects that are NaN in x or var (no trials of
    this type) are dropped and do not count toward N.

    For pint-quantified xarray input with t-statistics use `weighted_group_average`.
    """
    ok = np.isfinite(x) & np.isfinite(var)
    with np.errstate(divide='ignore', invalid='ignore'):
        x   = np.where(ok, x, 0.0)
        w   = np.where(ok, 1.0 / var, 0.0)
        sw  = w.sum(axis, keepdims=True)
        mu1 = (w * x).sum(axis, keepdims=True) / sw
        Q   = (w * (x - mu1) ** 2).sum(axis, keepdims=True)
        C   = sw - (w ** 2).sum(axis, keepdims=True) / sw
        N   = ok.sum(axis, keepdims=True)
        tau = np.clip((Q - (N - 1)) / C, 0, None)
        w2  = np.where(ok, 1.0 / (tau + var), 0.0)
        return (w2 * x).sum(axis) / w2.sum(axis)


def group_mean(hrf, var, dim='subj'):
    """dl_weighted_mean over `dim` for whole DataArrays."""
    return xr.apply_ufunc(dl_weighted_mean, hrf, var,
                          input_core_dims=[[dim], [dim]], kwargs={'axis': -1})


def bootstrap_ci(x, var, B=1000, alpha=0.05, rng=None, chunk=500):
    """
    Percentile bootstrap CI for dl_weighted_mean, resampling subjects with replacement.

    x, var : np.ndarray [n_subj, n_time]. Subjects without data are dropped first so
    every draw is over the subjects that actually have this trial type.
    """
    if rng is None:
        rng = np.random.default_rng()
    ok = np.isfinite(x).all(axis=1) & np.isfinite(var).all(axis=1)
    x, var = x[ok], var[ok]
    n_subj = x.shape[0]
    idx  = rng.choice(n_subj, size=(B, n_subj), replace=True)
    boot = np.concatenate([dl_weighted_mean(x[i], var[i], axis=1)
                           for i in np.array_split(idx, max(1, B // chunk))])
    ci_lo, ci_hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return ci_lo, ci_hi


def permutation_p(null, observed, sided='two'):
    """
    p-value of `observed` against a permutation null, (k + 1) / (B + 1) with k the number of the B null values at
    least as extreme (Phipson & Smyth 2010), so p is never 0 (smallest possible: 1 / (B + 1)).
    sided : 'two' -> |null| >= |observed|;  'one' -> null >= observed (one-sided, H1: positive correlation)
    """
    null = np.asarray(null)
    if sided == 'two':
        return float((np.sum(np.abs(null) >= np.abs(observed)) + 1) / (null.size + 1))
    if sided == 'one':
        return float((np.sum(null >= observed) + 1) / (null.size + 1))
    raise ValueError(f"sided must be 'two' or 'one', not {sided!r}")


def signflip_correlation_null(data, mse, reference, B, rng):
    """
    Null distribution of the spatial correlation between `reference` and the group map
    of `data`, by randomly flipping the sign of each subject's map.

    data, mse : DataArrays with dims (subj, parcel), matching `reference` parcel order
    The DerSimonian-Laird t-map is recomputed for every sign flip.
    Returns null_r [B]; turn it into a p-value with permutation_p.
    """
    ref = np.asarray(reference).real
    n_subj = data.sizes['subj']
    null = np.empty(B)
    for b in range(B):
        signs = xr.DataArray(rng.choice([-1, 1], size=n_subj), dims='subj', coords={'subj': data.subj})
        img = weighted_group_average(data * signs, mse)[1]
        null[b] = stats.pearsonr(ref, np.asarray(img).real).statistic
    return null
