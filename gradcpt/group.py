"""
Stage 5 - group files: all subjects' results stacked, parcels covered by too few fNIRS subjects set to NaN.

    <modality>_desc-evoked[Zone]_hrf   hrf, variance (subj x parcel x time x chromo x trial_type) [, cov_inout]; fNIRS: n_subj
    <modality>_vtc                     z, var_z (subj x LAG x chromo x parcel); mean, tval (DerSimonian-Laird)
"""
import os

import xarray as xr

from . import io, paths
from .fmri import fmri_subjects
from .headmodel import load_head_model
from .stats import weighted_group_average
from .subjects import fnirs_subjects


def _subjects(cfg, modality):
    return fnirs_subjects(cfg) if modality == 'fnirs' else fmri_subjects(cfg)


def _stack(results, key):
    return xr.concat([r[key] for r in results], dim='subj')


def compile_hrf(cfg, modality, split):
    res = [io.load(paths.hrf(cfg, modality, s, split)) for s in _subjects(cfg, modality)]
    out = {k: _stack(res, k) for k in (['hrf', 'variance'] + (['cov_inout'] if split else []))}
    if modality == 'fnirs':
        parcels = load_head_model(cfg, parcels='sensitive', with_head=False).parcels
        out = {k: v.reindex(parcel=parcels) for k, v in out.items()}
        out['variance'] = out['variance'].where(out['variance'] != 0, 1e-20)
        n = (out['hrf'].notnull() & out['variance'].notnull()).all(['time', 'chromo']).sum('subj')
        for k in ('hrf', 'variance'):
            out[k] = out[k].where(n >= cfg.coverage.min_subjects)
        out['n_subj'] = n
    return out


def compile_vtc(cfg, modality):
    subjects = _subjects(cfg, modality)
    res = [io.load(paths.vtc(cfg, modality, s)) for s in subjects]
    z, var = (xr.concat([r[k].expand_dims(subj=[s]) for s, r in zip(subjects, res)], dim='subj') for k in ('z', 'var_z'))
    keep = True
    if modality == 'fnirs':
        parcels = load_head_model(cfg, parcels='sensitive', with_head=False).parcels
        z, var = z.reindex(parcel=parcels), var.reindex(parcel=parcels)
        keep = (z.notnull() & var.notnull()).sum('subj') >= cfg.coverage.min_subjects
        z, var = z.where(keep), var.where(keep)
    mean, tval, _, _ = weighted_group_average(z, var)
    if modality == 'fnirs':
        mean, tval = mean.where(keep), tval.where(keep)
    return {'z': z, 'var_z': var, 'mean': mean, 'tval': tval}


def compile_all(cfg):
    """
    Every group file, each on its own (seconds; always recompiled). A file whose subject results are not all there is
    skipped - never made from fewer subjects - and reported; the others are still made.
    """
    jobs = []
    for modality in ('fnirs', 'fmri'):
        for split in (False, True):
            jobs.append((paths.group_hrf(cfg, modality, split), [paths.hrf(cfg, modality, s, split) for s in _subjects(cfg, modality)],
                         lambda m=modality, sp=split: compile_hrf(cfg, m, sp), modality))
        jobs.append((paths.group_vtc(cfg, modality), [paths.vtc(cfg, modality, s) for s in _subjects(cfg, modality)],
                     lambda m=modality: compile_vtc(cfg, m), modality))
    missing_any = False
    for out, needed, make, modality in jobs:
        missing = [p for p in needed if not os.path.exists(p)]
        if missing:
            missing_any = True
            print(f'SKIPPED {os.path.basename(out)}: {len(missing)} of {len(needed)} subject files missing, e.g. {missing[0]}')
            continue
        io.save(cfg, make(), out, Subjects=_subjects(cfg, modality))
        print(f'made {os.path.basename(out)} ({len(needed)} subjects)', flush=True)
    if missing_any:
        raise SystemExit('some group files were not made: finish the stages above and run this again')
