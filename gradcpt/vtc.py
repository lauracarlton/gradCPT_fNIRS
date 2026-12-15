"""
Stage 4 - relation of every parcel time series to the variance time course (VTC), for a range of lags.

Per lag: smoothed VTC delayed by the lag and interpolated onto the image time axis -> samples outside the VTC cropped ->
runs concatenated (run-number order) -> Spearman correlation, Fisher z and its variance 1.06 / (n_eff - 3).
Output: dict(z, corr, var_z, n_eff), dims LAG x chromo x parcel.
"""
import numpy as np
import scipy.stats as stats
import xarray as xr

from . import io, paths
from .behavior import vtc_series
from .subjects import fnirs_runs


def lag_values(cfg):
    L = cfg.vtc.lags_s
    return np.arange(L.min, L.max + L.step, L.step)


def vtc_on_image_time(cfg, events, ts, lag):
    """The run and the delayed VTC on the same time axis, cropped to the samples covered by the VTC."""
    v = np.interp(ts.time.values, events['onset'].to_numpy() + lag, vtc_series(cfg, events))
    tol = cfg.vtc.flat_tail_tol
    keep = np.where(~(np.isclose(v, v[0], atol=tol) | np.isclose(v, v[-1], atol=tol)))[0]
    return ts.isel(time=keep), v[keep]


def _autocorr(a, maxlag):
    """Autocorrelation of each column of a standardised (time x k) array at lags 1..maxlag (FFT)."""
    n = a.shape[0]
    nfft = 1 << int(np.ceil(np.log2(2 * n - 1)))
    f = np.fft.rfft(a, nfft, axis=0)
    ac = np.fft.irfft(f * np.conj(f), nfft, axis=0)[:maxlag + 1]
    return ac[1:] / ac[0]


def neff_bartlett(rx_std, rz_std):
    """
    Effective sample size of a correlation between autocorrelated series (Bartlett / Bayley-Hammersley):
        n_eff = n / (1 + 2 sum_{k=1..M} r_x(k) r_z(k)),
    r_x, r_z the autocorrelations of the two (ranked) series; M = the last lag before the regressor's
    autocorrelation first drops to <= 0. Clipped to [4, n]. rx_std: (time x parcel), rz_std: (time,).
    """
    n = rx_std.shape[0]
    rz_ac = _autocorr(rz_std[:, None], n // 2)[:, 0]
    nonpos = np.where(rz_ac <= 0)[0]
    M = int(nonpos[0]) if len(nonpos) else n // 4          # lags 1..M with r_z > 0
    M = max(M, 1)
    rx_ac = _autocorr(rx_std, M)                            # (M x parcel)
    s = (rx_ac * rz_ac[:M, None]).sum(0)
    return np.clip(n / (1 + 2 * s), 4, n), M


def spearman(ts, vtc):
    """Spearman rho of each parcel with the VTC, Fisher z and its variance. ts: time x parcel (numpy)."""
    n = len(vtc)
    rv = stats.rankdata(vtc)
    rx = stats.rankdata(ts, axis=0)
    rv0, rx0 = rv - rv.mean(), rx - rx.mean(0)
    # the product-moment sum is divided by n - 1 and the SDs use n, as in the original analysis
    rho = (rx0 / rx.std(0) * (rv0 / rv.std())[:, None]).sum(0) / (n - 1)
    n_eff, _ = neff_bartlett(rx0 / rx.std(0, ddof=1), rv0 / rv.std(ddof=1))
    return {'corr': rho, 'z': np.arctanh(rho), 'n_eff': n_eff, 'var_z': 1.06 / (n_eff - 3)}


def vtc_analysis(cfg, runs, events, lags=None):
    """runs (parcel time series) and events: one entry per run, in the order they are concatenated."""
    out = {}
    for lag in lag_values(cfg) if lags is None else lags:
        pieces = [vtc_on_image_time(cfg, e, r, lag) for e, r in zip(events, runs)]
        vtc = np.concatenate([v for _, v in pieces])
        res = {}
        chromos = list(runs[0].chromo.values)
        parcels = runs[0].parcel.values
        for ch in chromos:
            x = np.concatenate([p.sel(chromo=ch).pint.dequantify().transpose('time', 'parcel').values for p, _ in pieces])
            for k, v in spearman(x, vtc).items():
                res.setdefault(k, []).append(v)
        for k, v in res.items():
            out.setdefault(k, []).append(xr.DataArray(np.stack(v), dims=['chromo', 'parcel'],
                                                      coords={'chromo': chromos, 'parcel': parcels}).expand_dims(LAG=[lag]))
    return {k: xr.concat(v, dim='LAG') for k, v in out.items()}


def fnirs_subject(cfg, subject, overwrite=False):
    out = paths.vtc(cfg, 'fnirs', subject)
    if io.done(cfg, out, overwrite):
        return
    runs = fnirs_runs(cfg, subject)
    ts = [io.load(paths.imagerecon(cfg, subject, r, 'vtc'))['parcel_ts'] for r in runs]
    ts = [t.sel(parcel=t.parcel != 'scalp') for t in ts]
    events = [io.load(paths.preproc(cfg, subject, r, 'vtc'))['events'] for r in runs]
    print(f'{subject}: VTC analysis', flush=True)
    io.save(cfg, vtc_analysis(cfg, ts, events), out, RunOrder=runs)
