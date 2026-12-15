"""Analysed fNIRS subjects and their runs (fMRI: gradcpt/fmri.py)."""
import glob
import os
import re

from . import paths


def fnirs_subjects(cfg):
    root = cfg.paths.fnirs_root
    subs = sorted(d for d in os.listdir(root) if d.startswith('sub-') and os.path.isdir(os.path.join(root, d)))
    return [s for s in subs if s not in cfg.subjects.fnirs_exclude]


def _has_trials(events_file):
    """True if the file exists and holds gradCPT trials (a placeholder for a run without behaviour has no VTC column)."""
    if not os.path.exists(events_file):
        return False
    with open(events_file) as f:
        return 'VTC' in f.readline().rstrip('\n').split('\t')


def fnirs_runs(cfg, subject):
    """Run labels ('01', '02', ...) with both a .snirf and the trials' events file, in run-number order."""
    runs = [re.search(r'_run-(\d+)_nirs', f).group(1) for f in sorted(glob.glob(paths.raw_snirf(cfg, subject, '*')))]
    return [r for r in runs if _has_trials(paths.raw_events(cfg, subject, r))]
