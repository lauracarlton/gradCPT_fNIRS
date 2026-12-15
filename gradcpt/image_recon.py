"""
Stage 2 - image reconstruction: optical density -> HbO / HbR on the cortex, averaged into the 600 Schaefer parcels.

Per run: measurement variance from the optical density (bad channels: large variance, zero signal) -> reconstruction and
posterior variance per vertex -> parcel mean over the subject's valid vertices (gradcpt/coverage.py).
Output: dict(parcel_ts, vertex_mse).
"""
import numpy as np
import xarray as xr

import cedalion.dot  # noqa: F401  (registers ImageRecon dependencies)
from cedalion.dot import image_recon as ir
from cedalion.io.forward_model import load_Adot

from . import coverage, io, noise, paths
from .preprocessing import bad_channels
from .subjects import fnirs_runs


class FastImageRecon(ir.ImageRecon):
    """
    cedalion's ImageRecon with a faster 'apply the reconstruction to the data' step.

    cedalion forms the absorption image with xarray.dot, which (without the optional opt_einsum package) runs a
    plain einsum loop over 35k vertices x 561 channels x ~3.5k time points x 2 wavelengths: ~6 min per run. The
    same contraction as one BLAS matrix multiply per wavelength takes ~8 s and gives the same image
    (max relative difference 2e-15). Only this one method is replaced; the reconstruction matrices, the
    regularisation and the noise estimate are cedalion's own. Spatial basis functions are not used in this
    pipeline; if they were, cedalion's implementation is used.
    """

    def _get_image_mua(self, y):
        if self.sbf is not None:
            return super()._get_image_mua(y)
        try:
            sel_channels = [i for i in self._W.channel.values if i in y.channel.values]
            y = y.sel(channel=sel_channels)
            W = self._W.sel(channel=sel_channels)
        except KeyError:
            raise ValueError('This time series contains channel(s) which is/are not in the sensitivity matrix!')

        Wv = W.transpose('wavelength', 'vertex', 'channel').values        # (wavelength, vertex, channel)
        yv = y.transpose('channel', 'wavelength', 'time').values          # (channel, wavelength, time)
        image = np.stack([Wv[w] @ yv[:, w, :] for w in range(Wv.shape[0])])   # (wavelength, vertex, time)

        coords = {k: v for k, v in W.coords.items() if set(v.dims) <= {'wavelength', 'vertex'}}
        coords.update({k: v for k, v in y.coords.items()
                       if set(v.dims) <= {'wavelength', 'time'} and k not in coords})
        return xr.DataArray(image, dims=('wavelength', 'vertex', 'time'), coords=coords)


def reconstruct_run(cfg, recon, data, vertices, floor, alpha_meas):
    """data: stage-1 dict. vertices: bool over the forward-model vertices that are kept. floor, alpha_meas: gradcpt/noise.py"""
    c = cfg.image_recon
    od = data['od']
    bad = od.channel.isel(channel=np.where(bad_channels(cfg, data, od.channel.values))[0])
    var = noise.measurement_variance(cfg, data)
    var.loc[bad, :] = c.bad_channel_var
    var = xr.where(var < floor, floor, var)
    recon.alpha_meas = alpha_meas
    recon._W_input_hash = None          # cedalion caches W by c_meas only: recompute it for this alpha_meas
    od.loc[bad, :, :] = c.bad_channel_value
    var = var.stack(measurement=('channel', 'wavelength')).sortby('wavelength')

    keep = np.where(vertices)[0]
    ts = recon.reconstruct(od, c_meas=var).pint.to('molar').isel(vertex=keep)
    mse = recon.get_image_noise_posterior(var).pint.to('molar**2').isel(vertex=keep)
    return {'parcel_ts': ts.groupby('parcel').mean('vertex'), 'vertex_mse': mse}


def reconstruct_subject(cfg, subject, overwrite=False):
    cov_path = paths.coverage(cfg, subject)
    if not io.done(cfg, cov_path, overwrite):
        io.save(cfg, coverage.subject_coverage(cfg, subject), cov_path)
    vertices = coverage.vertices_used(io.load(cov_path))
    c = cfg.image_recon
    recon = None
    for run in fnirs_runs(cfg, subject):
        for analysis in ('evoked', 'vtc'):
            out = paths.imagerecon(cfg, subject, run, analysis)
            if io.done(cfg, out, overwrite):
                continue
            if recon is None:
                recon = FastImageRecon(load_Adot(cfg.paths.adot_file), recon_mode=c.recon_mode, alpha_meas=c.alpha_meas,
                                       alpha_spatial=c.alpha_spatial, lambda_R_conc=c.lambda_R, apply_c_meas=True,
                                       spatial_basis_functions=None)
            data = io.load(paths.preproc(cfg, subject, run, analysis))
            floor, alpha_meas = noise.parameters(cfg, analysis, data)
            print(f'{subject} run-{run}: image reconstruction ({analysis}), floor {floor:.3g}, alpha_meas {alpha_meas:.4g}',
                  flush=True)
            io.save(cfg, reconstruct_run(cfg, recon, data, vertices, floor, alpha_meas), out,
                    NoiseFloor=float(floor), AlphaMeas=float(alpha_meas))
