"""Behavioural performance per run, from the events tables (FIG2 B, FIGS_behaviour_totals)."""
import pandas as pd

from . import paths
from .behavior import in_zone, vtc_series
from .fmri import fmri_runs, fmri_subjects
from .subjects import fnirs_runs, fnirs_subjects


def run_metrics(cfg, events):
    """Commission error rate (mnt pressed), omission error rate (city not pressed), mean RT of correct presses (s)."""
    mnt, city, code = events.trial_type == 'mnt', events.trial_type == 'city', events.response_code
    commission, omission, correct = mnt & (code == -2), city & (code == -1), city & (code != -1)
    zone = in_zone(vtc_series(cfg, events))
    out = {}
    for name, use in (('', zone | ~zone), ('_Z', zone), ('_NZ', ~zone)):
        out['CE' + name] = (commission & use).sum() / (mnt & use).sum()
        out['OE' + name] = (omission & use).sum() / (city & use).sum()
        out['RT' + name] = events.reaction_time[correct & use].mean()
    return out


def subject_means(cfg, modality):
    """One row per subject: mean over its runs."""
    rows = []
    if modality == 'fnirs':
        for s in fnirs_subjects(cfg):
            for r in fnirs_runs(cfg, s):
                rows.append({'subject': s, **run_metrics(cfg, pd.read_csv(paths.raw_events(cfg, s, r), sep='\t'))})
    else:
        for s in fmri_subjects(cfg):
            for r in fmri_runs(cfg, s):
                rows.append({'subject': s, **run_metrics(cfg, pd.read_csv(paths.fmri_input(cfg, s, r, 'events.tsv'), sep='\t'))})
    return pd.DataFrame(rows).groupby('subject').mean()
