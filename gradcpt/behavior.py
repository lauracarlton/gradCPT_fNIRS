"""
Behaviour: the variance time course (VTC) and the in / out of the zone split. One definition, fNIRS and fMRI.

raw VTC     per run: reaction times of trials without a press (city omission errors, response_code -1; correctly
            withheld mountains, response_code 0) are linearly interpolated over trials (first / last trials: nearest
            value); VTC = |RT - mean| / SD of that series (population SD). Stored, unsmoothed, in the `VTC` column of
            every events file.
smoothed    the raw VTC smoothed with a Gaussian window, as MATLAB's  W = gausswin(L)/2; filtfilt(W, sum(W), VTC).
            gausswin(L) with alpha = 2.5 has SD (L-1)/(2 alpha) = 3.8 trials (FWHM about 9 trials, 7 s) for L = 20.
zone        in the zone: smoothed VTC <= its run median; out of the zone: above it.
"""
import numpy as np
import pandas as pd
from scipy.signal import filtfilt, windows


def no_press(events):
    """Bool per trial: no button press (city omission error or correctly withheld mountain)."""
    city, mnt, code = events['trial_type'] == 'city', events['trial_type'] == 'mnt', events['response_code'].astype(int)
    return ((city & (code == -1)) | (mnt & (code == 0))).to_numpy()


def raw_vtc(events):
    """Unsmoothed VTC of one run's events table."""
    rt = pd.to_numeric(events['reaction_time'], errors='coerce').where(~no_press(events))     # n/a -> NaN
    rt = rt.interpolate(method='linear', limit_direction='both').to_numpy()
    return np.abs(rt - rt.mean()) / rt.std()


def smooth_vtc(cfg, vtc):
    s = cfg.vtc_smoothing
    sigma = (s.window_trials - 1) / (2 * float(s.gausswin_alpha))
    w = windows.gaussian(s.window_trials, std=sigma) / 2
    return filtfilt(w, np.sum(w), np.asarray(vtc, float))


def vtc_series(cfg, events):
    """Smoothed VTC of one run (from the events file's `VTC` column)."""
    return smooth_vtc(cfg, events['VTC'])


def in_zone(vtc_smoothed):
    """Bool per trial: in the zone (at or below the run median)."""
    return vtc_smoothed <= np.median(vtc_smoothed)
