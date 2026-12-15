"""
FIG3: relation of the parcel time series to the VTC, fMRI vs fNIRS.

    A fMRI / B fNIRS t-map   C p-value and r of their correlation against the fNIRS lag   D sign-flip null   E scatter
"""
import os

import numpy as np
import scipy.stats as sps

from _common import GAP, LETTER, WIDTH, F, cfg, fc, head_model, image, io, panel, paths, plt, save
from er_panels import draw_brain
from gradcpt import clims, networks, stats
from gradcpt.headmodel import is_kept
from gradcpt.plotting import network_scatter, plot_null_distribution

d = paths.panels(cfg, 'FIG3')
hm = head_model()
fm, fn = io.load(paths.group_vtc(cfg, 'fmri')), io.load(paths.group_vtc(cfg, 'fnirs'))
LF, LN = F.vtc_lag_fmri, F.vtc_lag_fnirs


def maps(lag):
    """fMRI (lag LF) and fNIRS (lag) HbO t-maps on the kept parcels with a value in both."""
    x = fm['tval'].sel(LAG=LF, chromo='HbO', parcel=hm.parcels).sortby('parcel')
    y = fn['tval'].sel(LAG=lag, chromo='HbO', parcel=hm.parcels).sortby('parcel')
    ok = np.where(np.isfinite(x.values) & np.isfinite(y.values))[0]
    return x.isel(parcel=ok), y.isel(parcel=ok)


@panel
def brain(modality, res, lag):
    img = res['tval'].sel(LAG=lag, chromo='HbO', parcel=hm.parcels)
    what = 'fNIRS HbO' if modality == 'fnirs' else 'fMRI BOLD'
    return draw_brain(img, os.path.join(d, f'{modality}_tmap.png'), 'bwr', clims.vtc_limit(cfg, modality, lag),
                      f'{what}: VTC t-stat (lag = {lag:g} s)')


@panel
def correlation():
    rng = np.random.default_rng(F.seed)            # one stream over the lags
    r, p, null_path = [], [], None
    for lag in F.vtc_lags_tested:
        x, y = maps(lag)
        s = dict(LAG=lag, chromo='HbO', parcel=x.parcel.values)
        obs = sps.pearsonr(x.values, y.values).statistic
        null = stats.signflip_correlation_null(fn['z'].sel(**s), fn['var_z'].sel(**s), x, B=F.permutations, rng=rng)
        path = os.path.join(d, f'null_lag-{lag}.png')
        p.append(plot_null_distribution(null, obs, f'fMRI vs fNIRS spatial r: null\nlag fMRI = {LF:g} s, fNIRS = {lag:g} s', F.p_sided, path, figsize=(7, 7)))
        r.append(obs)
        null_path = path if lag == LN else null_path
        print(f'fNIRS lag {lag} s: r = {obs:.4f}, {x.sizes["parcel"]} parcels, p = {p[-1]:.2e} ({F.p_sided}-sided; '
              f'two-sided {stats.permutation_p(null, obs, "two"):.2e})', flush=True)
    fig, ax = plt.subplots(1, 2, figsize=[10, 5])
    fig.suptitle(f'fMRI vs fNIRS spatial r of the VTC t-maps (fMRI lag = {LF:g} s)', fontsize=20)
    for a, v, title in zip(ax, (p, r), (f'p-value ({F.p_sided}-sided)', 'Correlation')):
        a.plot(F.vtc_lags_tested, v, '.-', markersize=20)
        a.set_title(title, fontsize=18)
        a.grid(True)
        a.set_xlabel('fNIRS time lag (s)', fontsize=16)
        a.tick_params(labelsize=14)
    ax[0].axhline(0.05, color='k', ls='--')
    plt.tight_layout()
    path = os.path.join(d, 'r_and_p_vs_lag.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    return path, null_path


@panel
def scatter():
    x, y = maps(LN)
    xn, yn = stats.to_network_map(x, True), stats.to_network_map(y, True)
    nets = np.array([n for n in np.union1d(xn.parcel.values, yn.parcel.values) if is_kept(hm, n)])
    xv, yv = xn.reindex(parcel=nets).values.squeeze(), yn.reindex(parcel=nets).values.squeeze()
    path = os.path.join(d, 'scatter.png')
    network_scatter(x, y, xv, yv, nets, True, networks.network_colors(), r_network=sps.linregress(xv, yv).rvalue,
                    r_parcel=sps.linregress(x, y).rvalue, x_line=(float(x.min()), float(x.max())), save=path)
    return path


lag_panel, null_panel = correlation()
body, legend = fc.split_right_band(image(scatter()))
row3 = [('E', body, 1.0)] + ([('', legend, legend.height / body.height)] if legend is not None else [])
save(fc.compose_rows([[('A', image(brain('fmri', fm, LF)), 1.0), ('B', image(brain('fnirs', fn, LN)), 1.0)],
                      [('C', image(lag_panel), 1.0), ('D', image(null_panel), 1.0)], row3],
                     WIDTH, GAP, LETTER, valign=['bottom', 'bottom', 'top']), 'FIG3')
