"""Every file location.  <output_dir>/ fnirs/sub-XXX, fmri/sub-XXX, group, figures/panels, figures/compiled"""
import os

# `analysis` is 'evoked' or 'vtc' (the two fNIRS preprocessing branches)


def raw_snirf(cfg, subject, run):
    return os.path.join(cfg.paths.fnirs_root, subject, 'nirs', f'{subject}_task-{cfg.subjects.task}_run-{run}_nirs.snirf')


def raw_events(cfg, subject, run):
    return os.path.join(cfg.paths.fnirs_root, subject, 'nirs', f'{subject}_task-{cfg.subjects.task}_run-{run}_events.tsv')


def fmri_input(cfg, subject, run, kind):
    """kind: 'parcelTS.mat' | 'events.tsv' | 'info.json'"""
    return os.path.join(cfg.paths.fmri_root, subject, f'{subject}_task-{cfg.subjects.task}_run-{run}_{kind}')


def _out(cfg, *parts):
    return os.path.join(cfg.paths.output_dir, *parts)


def preproc(cfg, subject, run, analysis):
    return _out(cfg, 'fnirs', subject, f'{subject}_run-{run}_desc-{analysis}_preproc.pkl.gz')


def imagerecon(cfg, subject, run, analysis):
    return _out(cfg, 'fnirs', subject, f'{subject}_run-{run}_desc-{analysis}_imagerecon.pkl.gz')


def coverage(cfg, subject):
    return _out(cfg, 'fnirs', subject, f'{subject}_coverage.pkl.gz')


def hrf(cfg, modality, subject, split):
    return _out(cfg, modality, subject, f'{subject}_desc-evoked{"Zone" if split else ""}_hrf.pkl.gz')


def vtc(cfg, modality, subject):
    return _out(cfg, modality, subject, f'{subject}_vtc.pkl.gz')


def group_hrf(cfg, modality, split):
    return _out(cfg, 'group', f'{modality}_desc-evoked{"Zone" if split else ""}_hrf.pkl.gz')


def noise_model(cfg, analysis):
    return _out(cfg, 'group', f'fnirs_desc-{analysis}_noisemodel.pkl.gz')


def group_vtc(cfg, modality):
    return _out(cfg, 'group', f'{modality}_vtc.pkl.gz')


def panels(cfg, figure):
    d = _out(cfg, 'figures', 'panels', figure)
    os.makedirs(d, exist_ok=True)
    return d


def compiled(cfg):
    d = _out(cfg, 'figures', 'compiled')
    os.makedirs(d, exist_ok=True)
    return d


def logs(cfg):
    d = _out(cfg, 'logs')
    os.makedirs(d, exist_ok=True)
    return d
