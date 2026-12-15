"""
fMRI: the same event GLM and VTC analysis as fNIRS, on the parcel time series.

Input per run: parcelTS.mat (923 volumes x 600 Schaefer parcels, preprocessed upstream), events.tsv, info.json.
Each run is linearly interpolated onto the fNIRS sampling rate, stored as chromo 'HbO', with fNIRS parcel names.
The VTC is computed and smoothed as for fNIRS (gradcpt/behavior.py). There is no image-reconstruction variance.
"""
import json
import os
import re

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import interp1d
from scipy.io import loadmat

from cedalion import units
from cedalion.io import read_snirf

from . import io, paths
from .glm import event_glm
from .networks import fmri_parcels_to_nirs
from .subjects import fnirs_runs, fnirs_subjects
from .vtc import vtc_analysis


def fmri_subjects(cfg):
    """Every sub-* folder except fmri_exclude and subjects left without a run by the tune-out rule."""
    root = cfg.paths.fmri_root
    subs = sorted(d for d in os.listdir(root) if d.startswith('sub-') and os.path.isdir(os.path.join(root, d)))
    subs = [s for s in subs if s not in cfg.subjects.fmri_exclude]
    return [s for s in subs if not all(r in pause_runs(cfg, s) for r in _all_runs(cfg, s))]


def duplicate_runs(cfg, subject):
    """
    {run: earlier run} for runs whose parcel time series is identical to an earlier run of the same subject.
    In the source DataTable (Halko_Schaefer600_Yeo17.mat) both runs of every two-run session carry the same
    ParcelTC / events / behaviour (21 subjects); only their metadata differ. The true second run is not available.
    """
    runs = _all_runs(cfg, subject)
    data = {r: loadmat(paths.fmri_input(cfg, subject, r, 'parcelTS.mat'))['parcel_tc'] for r in runs}
    dup = {}
    for i, r in enumerate(runs):
        for prev in runs[:i]:
            if prev not in dup and data[r].shape == data[prev].shape and np.array_equal(data[r], data[prev],
                                                                                          equal_nan=True):
                dup[r] = prev
                break
    return dup


def _all_runs(cfg, subject):
    pat = re.compile(r'_run-(\d+)_parcelTS\.mat$')
    runs = [m.group(1) for f in os.listdir(os.path.join(cfg.paths.fmri_root, subject))
            for m in [pat.search(f)] if m]
    return sorted(runs)


def longest_pause_s(cfg, subject, run):
    """
    Longest stretch (s) of consecutive trials without a button press in one run: city omission errors
    (response_code -1) and correctly withheld mountains (mnt, response_code 0), summed trial durations.
    """
    ev = pd.read_csv(paths.fmri_input(cfg, subject, run, 'events.tsv'), sep='\t')
    no_press = (((ev.trial_type == 'city') & (ev.response_code == -1)) |
                ((ev.trial_type == 'mnt') & (ev.response_code == 0))).to_numpy()
    longest = cur = 0.0
    for nop, dur in zip(no_press, ev.duration.to_numpy()):
        cur = cur + dur if nop else 0.0
        longest = max(longest, cur)
    return longest


def pause_runs(cfg, subject):
    """{run: longest pause (s)} for runs whose longest pause is >= fmri.max_pause_s (none if that is null)."""
    thr = cfg.fmri.max_pause_s
    if not thr:
        return {}
    pauses = {r: longest_pause_s(cfg, subject, r) for r in _all_runs(cfg, subject)}
    return {r: p for r, p in pauses.items() if p >= thr}


def fmri_runs(cfg, subject):
    """
    Runs of a subject. Left out: runs with a pause >= fmri.max_pause_s (tune-out), and, with
    fmri.drop_duplicate_runs, a run identical to an earlier one.
    """
    runs = _all_runs(cfg, subject)
    paused = pause_runs(cfg, subject)
    if paused:
        print(f'{subject}: dropping run(s) with a tune-out >= {cfg.fmri.max_pause_s:g} s: '
              + ', '.join(f'run-{r} ({p:.0f} s)' for r, p in paused.items()), flush=True)
        runs = [r for r in runs if r not in paused]
    if cfg.fmri.drop_duplicate_runs:
        dup = duplicate_runs(cfg, subject)
        if dup:
            print(f'{subject}: dropping duplicate run(s) ' + ', '.join(f'run-{r} (= run-{p})' for r, p in dup.items()),
                  flush=True)
        runs = [r for r in runs if r not in dup]
    return runs


def target_sampling_rate(cfg):
    """fmri.resample_hz, or the sampling rate (Hz) of the first included fNIRS subject's first raw .snirf."""
    if cfg.fmri.resample_hz is not None:
        return float(cfg.fmri.resample_hz)
    subj = fnirs_subjects(cfg)[0]
    rec = read_snirf(paths.raw_snirf(cfg, subj, fnirs_runs(cfg, subj)[0]))[0]
    return float(rec['amp'].cd.sampling_rate)


def parcel_names(cfg):
    names = loadmat(os.path.join(cfg.paths.fmri_root, 'parcel_labels.mat'))['parcel_names']
    return fmri_parcels_to_nirs([str(p[0]) for p in names[0]])


def load_run(cfg, subject, run, fs, names, nan_fill=None):
    """
    One run as (parcel time series, events). Time series: HbO x parcel x time in the fNIRS sampling rate, unit
    'M' (units are arbitrary for fMRI). nan_fill replaces NaN samples (used by the VTC analysis).
    """
    tc = loadmat(paths.fmri_input(cfg, subject, run, 'parcelTS.mat'))['parcel_tc']
    with open(paths.fmri_input(cfg, subject, run, 'info.json')) as f:
        info = json.load(f)
    t_mri = np.arange(0, info['fmri_duration'], info['TR'])
    t_up = np.arange(0, info['fmri_duration'], 1 / fs)
    up = interp1d(t_mri, tc.T, kind='linear', bounds_error=False, fill_value='extrapolate')(t_up)

    ts = xr.DataArray(up, dims=['parcel', 'time'],
                      coords={'parcel': names, 'time': t_up, 'samples': ('time', np.arange(len(t_up)))})
    ts.time.attrs['units'] = units.s
    ts = ts.pint.quantify('M').expand_dims(chromo=['HbO'])
    if nan_fill is not None:
        ts = ts.where(~ts.isnull(), nan_fill * units.molar)
    events = pd.read_csv(paths.fmri_input(cfg, subject, run, 'events.tsv'), sep='\t')
    return ts, events


# the fMRI results do not depend on the fNIRS settings (channels, image_recon, selection, coverage)
SECTIONS = ('subjects', 'fmri', 'vtc_smoothing', 'evoked', 'vtc')


def load_subject(cfg, subject, nan_fill=None):
    fs, names = target_sampling_rate(cfg), parcel_names(cfg)
    loaded = [load_run(cfg, subject, r, fs, names, nan_fill) for r in fmri_runs(cfg, subject)]
    return [ts for ts, _ in loaded], [ev for _, ev in loaded]


def glm_subject(cfg, subject, overwrite=False):
    for split in (False, True):
        out = paths.hrf(cfg, 'fmri', subject, split)
        if not io.done(cfg, out, overwrite, SECTIONS):
            runs, events = load_subject(cfg, subject)
            print(f'{subject}: fMRI event GLM, zone split {split}', flush=True)
            io.save(cfg, event_glm(cfg, subject, runs, events, split), out)


def vtc_subject(cfg, subject, overwrite=False):
    out = paths.vtc(cfg, 'fmri', subject)
    if not io.done(cfg, out, overwrite, SECTIONS):
        runs, events = load_subject(cfg, subject, nan_fill=cfg.fmri.nan_fill)
        print(f'{subject}: fMRI VTC analysis', flush=True)
        io.save(cfg, vtc_analysis(cfg, runs, events), out)
