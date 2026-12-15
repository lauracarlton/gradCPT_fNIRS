"""
Measurement variance (c_meas) of the image reconstruction: its floor and alpha_meas (config: image_recon.noise).

c_meas of a channel = variance of the time differences of its optical density. Bad channels get
image_recon.bad_channel_var; every value below the floor is raised to it, so that no channel with an unusually low
variance gets an outsized weight in the reconstruction.

    rule fixed   c_meas of the analysed OD (after any filter); floor = image_recon.min_var; alpha_meas = image_recon.alpha_meas
    rule group   c_meas of the OD before the band-pass. Over the good channels and both wavelengths of every run of every
                 subject (one preprocessing branch): floor = floor_percentile-th percentile;
                 alpha_meas = K / median(c_meas, floored)   (cedalion.dot.estimate_alpha_meas). One pair per branch.
    rule run     as group, from the good channels of each run on its own.
"""
import numpy as np

from cedalion.dot import estimate_alpha_meas

from . import io, paths
from .preprocessing import bad_channels
from .subjects import fnirs_runs, fnirs_subjects


def measurement_variance(cfg, data):
    """c_meas (channel x wavelength) of one run's stage-1 dict."""
    if cfg.image_recon.noise.rule == 'fixed':
        return data['od'].diff('time').var('time')
    return data['c_meas'].copy()


def good_values(cfg, data):
    """c_meas of the run's good channels, both wavelengths, as a flat array."""
    var = measurement_variance(cfg, data)
    good = ~bad_channels(cfg, data, var.channel.values)
    v = var.transpose('channel', 'wavelength').values[good].ravel()
    return v[np.isfinite(v)]


def estimate(cfg, values):
    """(floor, alpha_meas) from pooled c_meas values."""
    n = cfg.image_recon.noise
    floor = float(np.percentile(values, n.floor_percentile))
    return floor, float(estimate_alpha_meas(np.maximum(values, floor), K=n.alpha_K))


def compute_group(cfg):
    """Rule group: pool every subject's runs, per preprocessing branch, and save the result."""
    for analysis in ('evoked', 'vtc'):
        values = np.concatenate([good_values(cfg, io.load(paths.preproc(cfg, s, r, analysis)))
                                 for s in fnirs_subjects(cfg) for r in fnirs_runs(cfg, s)])
        floor, alpha = estimate(cfg, values)
        io.save(cfg, {'floor': floor, 'alpha_meas': alpha, 'n_values': len(values)}, paths.noise_model(cfg, analysis),
                NoiseFloor=floor, AlphaMeas=alpha, NValues=len(values), MedianCmeas=float(np.median(values)))
        print(f'{analysis}: {len(values)} values, median c_meas {np.median(values):.3g}, floor {floor:.3g}, '
              f'alpha_meas {alpha:.4g}', flush=True)


def parameters(cfg, analysis, data):
    """(floor, alpha_meas) for one run's reconstruction."""
    rule = cfg.image_recon.noise.rule
    if rule == 'fixed':
        return cfg.image_recon.min_var, cfg.image_recon.alpha_meas
    if rule == 'group':
        g = io.load(paths.noise_model(cfg, analysis))
        return g['floor'], g['alpha_meas']
    if rule == 'run':
        return estimate(cfg, good_values(cfg, data))
    raise ValueError(f'image_recon.noise.rule must be fixed, group or run, not {rule!r}')
