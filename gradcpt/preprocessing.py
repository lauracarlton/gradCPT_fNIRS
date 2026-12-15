"""
Stage 1 - fNIRS preprocessing: raw .snirf -> optical density, per run and per analysis branch.

    evoked   no motion correction, no filter (AR-IRLS handles both in the GLM)
    vtc      TDDR motion correction and 0.01-0.5 Hz band-pass
Output: dict(od, c_meas (variance of the OD time differences, before the band-pass; channel x wavelength),
od_var_raw (the same before motion correction too: the flat-channel test, identical in both branches),
mean_amp (channel x wavelength, V), events).
"""
import pandas as pd

import cedalion.io
import cedalion.nirs
from cedalion import units
from cedalion.sigproc import frequency, motion, quality

from . import io, paths
from .subjects import fnirs_runs


def preprocess_run(cfg, subject, run, analysis):
    p = getattr(cfg, analysis).fnirs_preprocessing
    rec = cedalion.io.read_snirf(paths.raw_snirf(cfg, subject, run))[0]
    amp = rec['amp'].pint.dequantify().pint.quantify('V')
    amp = quality.repair_amp(amp, median_len=cfg.channels.amp_repair_median_len)

    od = cedalion.nirs.cw.int2od(amp)
    od.time.attrs['units'] = units.s
    od_var_raw = od.where(~od.isnull(), cfg.channels.od_floor).diff('time').var('time').pint.dequantify()   # flat-channel test
    if p.tddr:
        od = motion.tddr(od)
    od = od.where(~od.isnull(), cfg.channels.od_floor)
    c_meas = od.diff('time').var('time').pint.dequantify()     # measurement variance, before any filter
    if p.fmax_hz > 0:
        od = frequency.freq_filter(od, p.fmin_hz * units.Hz, p.fmax_hz * units.Hz)
    return {'od': od, 'c_meas': c_meas, 'od_var_raw': od_var_raw, 'mean_amp': amp.mean('time').pint.dequantify(),
            'events': pd.read_csv(paths.raw_events(cfg, subject, run), sep='\t')}


def bad_channels(cfg, data, channels=None):
    """
    Bool per channel of one run (stage-1 dict), in the order of `channels` (default: data['mean_amp']'s):
    too dark, saturated or flat at either wavelength.
    """
    c = cfg.channels
    amp, var = data['mean_amp'], data['od_var_raw']
    if channels is not None:
        amp, var = amp.sel(channel=channels), var.sel(channel=channels)
    return ((amp.min('wavelength') < c.min_amp_V) | (amp.max('wavelength') >= c.max_amp_V)
            | (var.min('wavelength') < c.flat_var)).values


def preprocess_subject(cfg, subject, overwrite=False):
    for run in fnirs_runs(cfg, subject):
        for analysis in ('evoked', 'vtc'):
            out = paths.preproc(cfg, subject, run, analysis)
            if not io.done(cfg, out, overwrite):
                print(f'{subject} run-{run}: preprocessing ({analysis})', flush=True)
                io.save(cfg, preprocess_run(cfg, subject, run, analysis), out)
