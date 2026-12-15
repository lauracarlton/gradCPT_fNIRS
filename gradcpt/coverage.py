"""
Subject-specific coverage (config: coverage).

A vertex is valid for a subject if
    A  it is cortical and its log10 summed sensitivity exceeds selection.sensitivity_thresh at both wavelengths, and
    B  in every run and at both wavelengths, good channels hold >= min_good_frac of its summed squared sensitivity.
A parcel is covered by a subject with >= min_valid_vertices valid vertices that are >= min_parcel_frac of the parcel.
"""
import numpy as np
import pandas as pd

from . import io, paths
from .headmodel import load_head_model
from .preprocessing import bad_channels
from .subjects import fnirs_runs, fnirs_subjects


def subject_coverage(cfg, subject):
    """dict(valid: bool per brain vertex, parcels: DataFrame(n_vertices, n_valid, covered))"""
    c = cfg.coverage
    hm = load_head_model(cfg, parcels='sensitive', with_head=False)
    A = hm.Adot_brain.transpose('channel', 'vertex', 'wavelength')
    a = np.asarray(A.pint.dequantify().values, float)
    cortex = ~hm.medial_wall.values
    with np.errstate(divide='ignore'):
        mask_a = (np.log10(a.sum(0)) > cfg.selection.sensitivity_thresh).all(1) & cortex
    a2 = a[:, mask_a] ** 2

    valid = mask_a.copy()
    for run in fnirs_runs(cfg, subject):
        data = io.load(paths.preproc(cfg, subject, run, 'evoked'))       # bad channels: the same in both branches
        good = ~bad_channels(cfg, data, A.channel.values)
        frac = a2[good].sum(0) / a2.sum(0)
        valid[mask_a] &= (frac >= c.min_good_frac).all(1)

    n_vertices = pd.Series(hm.vertex_parcels[cortex]).value_counts().sort_index()
    n_valid = pd.Series(hm.vertex_parcels[valid]).value_counts().reindex(n_vertices.index).fillna(0).astype(int)
    covered = (n_valid >= c.min_valid_vertices) & (n_valid / n_vertices >= c.min_parcel_frac)
    return {'valid': valid, 'parcels': pd.DataFrame({'n_vertices': n_vertices, 'n_valid': n_valid, 'covered': covered}),
            'vertex_parcels': hm.vertex_parcels, 'is_brain': hm.Adot.is_brain.values}


def vertices_used(cov):
    """Bool over all forward-model vertices: valid and in a covered parcel."""
    names = cov['parcels'].index[cov['parcels']['covered']]
    use = np.zeros(len(cov['is_brain']), bool)
    use[np.where(cov['is_brain'])[0]] = cov['valid'] & np.isin(cov['vertex_parcels'], names)
    return use


def subjects_per_parcel(cfg):
    """Bool DataFrame (parcel x subject): covered."""
    return pd.DataFrame({s: io.load(paths.coverage(cfg, s))['parcels']['covered'] for s in fnirs_subjects(cfg)})


def group_parcels(cfg, trial_type=None, split=False):
    """Parcels with >= coverage.min_subjects subjects (with data for `trial_type`, if given)."""
    if trial_type is None:
        n = subjects_per_parcel(cfg).sum(axis=1)
    else:
        n = io.load(paths.group_hrf(cfg, 'fnirs', split))['n_subj'].sel(trial_type=trial_type).to_series()
    return list(n.index[n >= cfg.coverage.min_subjects])
