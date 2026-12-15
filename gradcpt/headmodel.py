"""
ICBM152 head model, the probe's sensitivity and the parcel / network selection (config: selection, coverage).

    sensitive parcel   >= min_parcel_frac of its vertices have log10 summed sensitivity > sensitivity_thresh
    kept parcel        sensitive, and covered in >= coverage.min_subjects subjects
    kept network       >= min_network_parcels kept parcels
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

import cedalion.dot as dot
from cedalion.io.forward_model import load_Adot

from .networks import MEDIAL_WALL_PARCELS, NETWORKS, base_network, network_label, network_labels


def load_head_model(cfg, parcels='covered', trial_type=None, split=False, with_head=True):
    """
    parcels: 'sensitive' (the probe's) or 'covered' (kept in the group; with trial_type, for that trial type:
    subjects without such trials do not count).
    """
    sel = cfg.selection
    Adot = load_Adot(cfg.paths.adot_file)
    Adot_brain = Adot.sel(vertex=Adot.is_brain.values)
    medial_wall = Adot_brain.parcel.isin(MEDIAL_WALL_PARCELS)
    vertex_parcels = Adot_brain.parcel.values

    intensity = np.log10(Adot_brain.sel(wavelength=sel.wavelength).sum('channel'))
    sensitive = (intensity > sel.sensitivity_thresh).values & ~medial_wall.values
    n_vert = pd.Series(1, index=vertex_parcels)[~medial_wall.values].groupby(level=0).sum()
    n_sens = pd.Series(1, index=vertex_parcels)[sensitive].groupby(level=0).sum()
    frac = (n_sens / n_vert).reindex(n_vert.index).fillna(0)
    kept = frac.index[frac.values >= sel.min_parcel_frac]
    if parcels == 'covered':
        from .coverage import group_parcels
        kept = kept.intersection(group_parcels(cfg, trial_type, split))

    Adot_parcel = Adot_brain.sel(vertex=sensitive & np.isin(vertex_parcels, kept)).groupby('parcel').sum('vertex')
    names = Adot_parcel.parcel.values

    total = pd.Series([network_label(p, False) for p in n_vert.index]).value_counts()
    n_kept = pd.Series([network_label(p, False) for p in names]).value_counts()
    counts = pd.DataFrame({'n_total': total, 'n_kept': n_kept}).fillna(0).astype(int)
    counts['kept'] = counts['n_kept'] >= sel.min_network_parcels
    counts = counts.reindex([n for n in NETWORKS if n in counts.index])

    return SimpleNamespace(
        head=dot.get_standard_headmodel('icbm152') if with_head else None,
        Adot=Adot, Adot_brain=Adot_brain, Adot_parcel=Adot_parcel, medial_wall=medial_wall,
        vertex_parcels=vertex_parcels, parcels=names, wavelength=sel.wavelength,
        network_counts=counts, kept_networks=list(counts.index[counts['kept']]))


def is_kept(hm, label):
    """Is the network of `label` ('ContA' or 'ContA_LH') kept?"""
    return base_network(label) in hm.kept_networks


def network_sensitivity(hm, split_hemi):
    """Summed sensitivity per network."""
    s = hm.Adot_parcel.sel(wavelength=hm.wavelength).sum('channel').copy()
    s['parcel'] = network_labels(hm.parcels, split_hemi)
    return s.groupby('parcel').sum('parcel')
