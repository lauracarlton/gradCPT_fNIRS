"""
Stage 3 - event-based GLM on the parcel time series (one HRF per trial type), fNIRS and fMRI.

Per subject and variant (without / with the in / out of the zone split of correct omissions):
    runs concatenated -> HRF basis + Legendre drift + global signal -> AR-IRLS fit
    -> HRF = basis @ beta (baseline corrected) and its variance from the beta covariance.
fNIRS: the variance is multiplied by (residual variance + reconstruction variance) / residual variance.
Output: dict(hrf, variance[, cov_inout]).
"""
import operator
from functools import reduce

import numpy as np
import pandas as pd
import xarray as xr

import cedalion.models.glm as glm
from cedalion import units, xrutils
from cedalion.sigproc import frequency

from . import io, paths
from .behavior import in_zone, vtc_series
from .headmodel import load_head_model
from .subjects import fnirs_runs


def trial_types(split):
    if split:
        return ['mnt-correct-in', 'mnt-correct-out', 'mnt-incorrect', 'city-incorrect']
    return ['mnt-correct', 'mnt-incorrect', 'city-incorrect']


def make_stim(cfg, events, split):
    """
    Events of one run as GLM conditions (city = press, mountain = withhold):
      mnt, response_code 0    mnt-correct      correct omission   (split: mnt-correct-in / -out of the zone)
      mnt, response_code -2   mnt-incorrect    commission error
      city, response_code -1  city-incorrect   omission error
    """
    mnt = events[events['trial_type'] == 'mnt'].copy()
    mnt.loc[mnt['response_code'] == 0, 'trial_type'] = 'mnt-correct'
    mnt.loc[mnt['response_code'] == -2, 'trial_type'] = 'mnt-incorrect'
    city = events[(events['trial_type'] == 'city') & (events['response_code'] == -1)].copy()
    city['trial_type'] = 'city-incorrect'
    if split:
        zone = in_zone(vtc_series(cfg, events))[mnt.index]
        correct = (mnt['trial_type'] == 'mnt-correct').to_numpy()
        mnt.loc[correct & zone, 'trial_type'] = 'mnt-correct-in'
        mnt.loc[correct & ~zone, 'trial_type'] = 'mnt-correct-out'
    return pd.concat([mnt, city], ignore_index=True)


def hrf_basis(cfg):
    b = cfg.evoked.hrf_basis
    return glm.GaussianKernels(b.t_pre_s * units.s, b.t_post_s * units.s, b.t_delta_s * units.s, b.t_std_s * units.s)


def concatenate_runs(runs, stims):
    """Join runs along time (continuous time axis, shifted event onsets). Returns Y_all, stim_df, runs_updated."""
    offset = 0
    runs_updated, stim_updated = [], []
    run_unit = runs[0].pint.units
    for s, ts in zip(stims, runs):
        time = ts.time.values
        new_time = time + offset
        ts_new = ts.copy(deep=True).pint.dequantify().pint.quantify(run_unit)
        ts_new = ts_new.assign_coords({'time': new_time, 'samples': ('time', np.arange(len(new_time)))})
        s = s.copy()
        s['onset'] += offset
        stim_updated.append(s)
        runs_updated.append(ts_new)
        offset = new_time[-1] + (time[1] - time[0])
    Y_all = xr.concat(runs_updated, dim='time')
    Y_all = Y_all.assign_coords({'samples': ('time', np.arange(len(Y_all.time)))})
    Y_all.time.attrs['units'] = units.s
    return Y_all, pd.concat(stim_updated, ignore_index=True), runs_updated


def drift_regressors(runs, order):
    out = []
    for i, run in enumerate(runs):
        d = glm.design_matrix.drift_legendre_regressors(run, order)
        d.common = d.common.assign_coords({'regressor': [f'Drift {x} run {i}' for x in range(order + 1)]})
        out.append(d)
    return reduce(operator.and_, out)


def global_signal_regressors(runs):
    """One regressor per run: the mean over parcels (per chromophore)."""
    out = []
    for i, run in enumerate(runs):
        spatial_dim = xrutils.other_dim(run, 'time', 'chromo')
        reg = run.pint.dequantify().mean(spatial_dim, skipna=True).expand_dims('regressor')
        reg = reg.assign_coords({'regressor': ['global']}).transpose('time', 'regressor', ...)
        gs = glm.design_matrix.DesignMatrix(common=reg, channel_wise=[])
        gs.common = gs.common.assign_coords({'regressor': [f'GS run {i}']}).reset_coords('samples', drop=True)
        out.append(gs)
    return reduce(operator.and_, out)


def hrf_from_beta(betas, basis_hrf):
    """HRF(t) = sum_i beta_i basis_i(t), baseline (t < 0) subtracted."""
    basis = basis_hrf.rename({'component': 'regressor'}).assign_coords(regressor=betas.regressor.values)
    hrf = xr.dot(betas, basis, dims='regressor')
    if (hrf.time < 0).sum() != 0:
        hrf = hrf - hrf.sel(time=hrf.time[hrf.time < 0]).mean('time')
    return hrf


def hrf_variance(cov, basis_hrf):
    """Var(HRF)(t) = diag(B Cov B^T)."""
    basis = basis_hrf.rename({'component': 'regressor_c'}).assign_coords(regressor_c=cov.regressor_c.values)
    tmp = xr.dot(cov, basis, dims='regressor_c').rename({'regressor_r': 'regressor'})
    return xr.dot(basis.rename({'regressor_c': 'regressor'}), tmp, dims='regressor')


def inout_covariance(cov_params, weight, basis_hrf):
    """
    Covariance over time between the in-zone and out-of-zone HRFs, cov(HRF_in(t), HRF_out(t)), from the
    reweighted beta covariance. Regressors are picked by name ('HRF mnt-correct-in 03', ...).
    """
    names = np.asarray(cov_params.regressor_r.values).astype(str)
    sel = {}
    for tt in ('mnt-correct-in', 'mnt-correct-out'):
        idx = [i for i, n in enumerate(names) if n.rsplit(' ', 1)[0] == f'HRF {tt}']
        if not idx:
            raise RuntimeError(f'no regressors found for {tt}')
        sel[tt] = idx
    n_comp = len(sel['mnt-correct-in'])
    cov = cov_params.isel(regressor_r=sel['mnt-correct-in'], regressor_c=sel['mnt-correct-out'])
    cov = (weight * cov).assign_coords(regressor_r=np.arange(n_comp), regressor_c=np.arange(n_comp))
    B_r = basis_hrf.rename({'component': 'regressor_r'}).assign_coords(regressor_r=np.arange(n_comp))
    B_c = basis_hrf.rename({'component': 'regressor_c'}).assign_coords(regressor_c=np.arange(n_comp))
    tmp = xr.dot(B_r, cov, dims='regressor_r')                # time x (regressor_c) x ...
    cov_t = xr.dot(tmp, B_c, dims='regressor_c')              # time dims align -> diagonal in time
    return cov_t


def _hrf_time_axis(cfg, run, n):
    b = cfg.evoked.hrf_basis
    fs = frequency.sampling_rate(run).to('Hz')
    dt = np.round(1 / fs, 3)
    before = int(np.ceil((b.t_pre_s * units.s * fs).magnitude))
    after = int(np.ceil((b.t_post_s * units.s * fs).magnitude))
    return np.linspace(-before * dt, after * dt, n)


def event_glm(cfg, subject, runs, events, split, recon_var=None):
    """runs (parcel time series) and events: one entry per run. recon_var: reconstruction variance per parcel (fNIRS)."""
    stims = [make_stim(cfg, e, split) for e in events]
    prepared = []
    for run in runs:
        run = run.copy(deep=True)
        run = run.assign_coords({'samples': ('time', np.arange(len(run.time)))})
        run.time.attrs['units'] = units.s
        prepared.append(run)
    Y, stim, shifted = concatenate_runs(prepared, stims)

    basis = hrf_basis(cfg)
    design = glm.design_matrix.hrf_regressors(Y, stim, basis)
    design &= drift_regressors(shifted, cfg.evoked.drift_order)
    if cfg.evoked.global_signal:
        design &= global_signal_regressors(shifted)
    design.common = design.common.fillna(0)
    fit = glm.fit(Y, design, noise_model=cfg.evoked.noise_model)
    betas, cov = fit.sm.params, fit.sm.cov_params()

    weight = 1.0
    if recon_var is not None:
        resid_var = (Y.pint.dequantify() - xr.dot(design.common, betas, dim='regressor')).var('time')
        weight = (resid_var + recon_var.pint.dequantify()) / resid_var

    B = basis(Y)
    hrfs, variances = [], []
    for tt in stim['trial_type'].unique():
        name = f'HRF {tt}'
        b = betas.sel(regressor=betas.regressor.str.startswith(name))
        c = cov.sel(regressor_r=cov.regressor_r.str.startswith(name), regressor_c=cov.regressor_c.str.startswith(name))
        hrfs.append(hrf_from_beta(b, B).expand_dims({'trial_type': [tt]}))
        variances.append(hrf_variance(weight * c, B).expand_dims({'trial_type': [tt]}))
    hrf, var = xr.concat(hrfs, dim='trial_type'), xr.concat(variances, dim='trial_type')
    time = _hrf_time_axis(cfg, prepared[0], hrf.sizes['time'])

    def tidy(a):
        a = a.assign_coords(time=time).transpose('parcel', 'time', 'chromo', 'trial_type')
        a = a.reindex(trial_type=trial_types(split))
        a = a.pint.dequantify() if getattr(a.pint, 'units', None) is not None else a
        return a.expand_dims(subj=[subject])

    out = {'hrf': tidy(hrf), 'variance': tidy(var)}
    if split:
        c = inout_covariance(cov, weight, B).assign_coords(time=time).transpose('chromo', 'parcel', 'time')
        out['cov_inout'] = c.expand_dims(subj=[subject])
    return out


def fnirs_subject(cfg, subject, overwrite=False):
    todo = [s for s in (False, True) if not io.done(cfg, paths.hrf(cfg, 'fnirs', subject, s), overwrite)]
    if not todo:
        return
    runs = fnirs_runs(cfg, subject)
    events = [io.load(paths.preproc(cfg, subject, r, 'evoked'))['events'] for r in runs]
    recon = [io.load(paths.imagerecon(cfg, subject, r, 'evoked')) for r in runs]
    # reconstruction variance of the parcel mean, averaged over runs
    vv = xr.concat([r['vertex_mse'] for r in recon], dim='run').sum('run') / len(runs) ** 2
    recon_var = vv.groupby('parcel').sum('vertex') / vv.groupby('parcel').count() ** 2
    sensitive = load_head_model(cfg, parcels='sensitive', with_head=False).parcels
    ts = [r['parcel_ts'].sel(parcel=r['parcel_ts'].parcel.isin(sensitive)) for r in recon]
    for split in todo:
        print(f'{subject}: event GLM, {ts[0].sizes["parcel"]} parcels, zone split {split}', flush=True)
        io.save(cfg, event_glm(cfg, subject, ts, events, split, recon_var), paths.hrf(cfg, 'fnirs', subject, split))
