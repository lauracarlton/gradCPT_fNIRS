"""
Colour limits of the t-maps: +/- the 99th percentile of |t| (rounded to 0.1) over the probe's sensitive parcels.
Maps compared with each other share a limit:
    evoked response   per modality, GLM (trial types / zone split) and window, trial types pooled, HbO (applied to HbR)
    out - in          per modality and window;  FIG7: the larger of its two windows
    VTC               per modality and lag (fNIRS: HbO and HbR pooled)
"""
from functools import lru_cache

import numpy as np

from . import io, paths, stats
from .headmodel import load_head_model

SHOWN = {False: ['mnt-correct', 'mnt-incorrect', 'city-incorrect'], True: ['mnt-correct-in', 'mnt-correct-out']}
_group = lru_cache(maxsize=None)(io.load)


@lru_cache(maxsize=1)
def _sensitive(adot_file, cfg):
    return load_head_model(cfg, parcels='sensitive', with_head=False).parcels


def _limit(cfg, t):
    v = np.abs(np.asarray(t, float))
    return round(float(np.percentile(v[np.isfinite(v)], cfg.figures.tval_percentile)), 1)


def er_limit(cfg, modality, window, split):
    r = _group(paths.group_hrf(cfg, modality, split))
    sel = dict(parcel=_sensitive(cfg.paths.adot_file, cfg), trial_type=SHOWN[split])
    mag, var = stats.window_magnitude(r['hrf'].sel(**sel), r['variance'].sel(**sel), window)
    return _limit(cfg, stats.weighted_group_average(mag, var)[1].sel(chromo='HbO'))


def diff_limit(cfg, modality, window):
    r = _group(paths.group_hrf(cfg, modality, True))
    p = dict(parcel=_sensitive(cfg.paths.adot_file, cfg))
    mag, var = stats.in_vs_out_diff(r['hrf'].sel(**p), r['variance'].sel(**p), r['cov_inout'].sel(**p), window)
    return _limit(cfg, stats.weighted_group_average(mag, var)[1].sel(chromo='HbO'))


def vtc_limit(cfg, modality, lag):
    t = _group(paths.group_vtc(cfg, modality))['tval']
    return _limit(cfg, t.sel(LAG=lag, parcel=_sensitive(cfg.paths.adot_file, cfg)))


def labels(lim):
    return f'{-lim:g}', f'{lim:g}'
