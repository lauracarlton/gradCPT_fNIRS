"""Evoked-response panels (FIG4, FIG5, FIG7, FIGS_*). Every function writes PNGs to `folder` and returns their paths."""
import os

import numpy as np
import scipy.stats as sps
from statsmodels.stats.multitest import multipletests

from _common import F, cfg, group, head_model, panel, plt
from gradcpt import clims, networks, stats
from gradcpt.headmodel import is_kept, network_sensitivity
from gradcpt.plotting import network_scatter, parcel_to_vertex, plot_null_distribution, plot_trace, render_brain_views

NAME = {'fnirs': 'fNIRS', 'fmri': 'fMRI'}


def window_name(w):
    return f'{w[0]:g}to{w[1]:g}'


def window_data(modality, window, split, parcels, trial_type, chromo='HbO'):
    """Per-subject magnitude and variance in the window (subj x parcel, parcels sorted)."""
    r = group(modality, split)
    s = dict(chromo=chromo, trial_type=trial_type, parcel=parcels)
    mag, var = stats.window_magnitude(r['hrf'].sel(**s), r['variance'].sel(**s), window)
    return mag.sortby('parcel'), var.sortby('parcel')


def diff_data(modality, window, parcels, chromo='HbO'):
    """Per-subject out - in magnitude and variance in the window."""
    r = group(modality, True)
    s = dict(chromo=chromo, parcel=parcels)
    mag, var = stats.in_vs_out_diff(r['hrf'].sel(**s), r['variance'].sel(**s), r['cov_inout'].sel(**s), window)
    return mag.sortby('parcel'), var.sortby('parcel')


def tmap(data):
    return stats.weighted_group_average(*data)[1]


def draw_brain(img, path, cmap, lim, title, unit='t-stat'):
    hm = head_model()
    render_brain_views(hm.head, parcel_to_vertex(img, hm), cmap=cmap, clim=[-lim, lim], title=title, colorbar=True,
                       cbar_labels=clims.labels(lim), cbar_unit=unit, save=path)
    return path


@panel
def er_map(folder, modality, trial_type, window, split, chromo='HbO'):
    """t-map of one trial type. fMRI is shown on the parcels the fNIRS keeps."""
    hm = head_model(trial_type, split)
    img = tmap(window_data(modality, window, split, hm.parcels, trial_type, chromo))
    what = 'BOLD' if modality == 'fmri' else chromo
    return draw_brain(img, os.path.join(folder, f'{modality}_tmap_{trial_type}_{window_name(window)}_{what}.png'), F.er_cmap,
                      clims.er_limit(cfg, modality, window, split),
                      f'{NAME[modality]} {what} t-stat\n{networks.TRIAL_TYPE_TITLES[trial_type]}')


@panel
def diff_map(folder, modality, window, limit=None, fdr=False):
    """Out - in of the zone t-map (correct omissions); fdr: only parcels significant after Benjamini-Hochberg."""
    hm = head_model()
    data = diff_data(modality, window, hm.parcels)
    t = tmap(data)
    if fdr:
        n = int(data[0].sizes['subj'])
        p = 2 * sps.t.sf(np.abs(t.values), df=n - 1)
        ok = np.isfinite(p)
        sig = np.zeros(p.shape, bool)
        sig[ok] = multipletests(p[ok], alpha=F.fdr_alpha, method='fdr_bh')[0]
        t = t.where(sig)
        print(f'FDR {modality} {window}: {sig.sum()} of {ok.sum()} parcels')
    return draw_brain(t, os.path.join(folder, f'{modality}_out_minus_in_{window_name(window)}{"_fdr" if fdr else ""}.png'), 'bwr',
                      limit or clims.diff_limit(cfg, modality, window),
                      f'{NAME[modality]} {"HbO" if modality == "fnirs" else "BOLD"}: Out \u2212 In of the Zone\n(t-stat, {window[0]:g}-{window[1]:g} s)')


NULL_TITLE = 'fMRI vs fNIRS spatial r: null'


def _null(folder, tag, fnirs, x_fmri, r, title=''):
    null = stats.signflip_correlation_null(*fnirs, x_fmri, B=F.permutations, rng=np.random.default_rng(F.seed))
    path = os.path.join(folder, f'null_{tag}.png')
    p = plot_null_distribution(null, r, title, F.p_sided, path)
    print(f'{tag}: r = {r:.4f}, permutation p = {p:.2e} ({F.p_sided}-sided; two-sided {stats.permutation_p(null, r, "two"):.2e})',
          flush=True)
    return path


@panel
def map_correlation(folder, trial_type, window, split, scatter=True):
    """Spatial correlation of the fMRI and fNIRS t-maps: sign-flip null and scatter -> paths (null, scatter)."""
    hm = head_model(trial_type, split)
    tag = f'{trial_type}_{window_name(window)}'
    f = window_data('fmri', window, split, hm.parcels, trial_type)
    n = window_data('fnirs', window, split, hm.parcels, trial_type)
    x_f, x_n = tmap(f), tmap(n)
    r = sps.pearsonr(x_f.values, x_n.values).statistic
    null = _null(folder, tag, n, x_f, r, NULL_TITLE if scatter else '')     # FIG5b labels its null row instead
    if not scatter:
        return null, None
    fn, nn = stats.to_network_map(f[0], True), stats.to_network_map(n[0], True)
    fv, nv = stats.to_network_map_var(f[1], True), stats.to_network_map_var(n[1], True)
    nets = np.array([k for k in np.union1d(fn.parcel.values, nn.parcel.values) if is_kept(hm, k)])
    xf = stats.weighted_group_average(fn.reindex(parcel=nets), fv.reindex(parcel=nets))[1].values
    xn = stats.weighted_group_average(nn.reindex(parcel=nets), nv.reindex(parcel=nets))[1].values
    path = os.path.join(folder, f'scatter_{tag}.png')
    network_scatter(x_f, x_n, xf, xn, nets, True, networks.network_colors(), r_network=sps.linregress(xf, xn).rvalue,
                    r_parcel=r, x_line=(float(xf.min()), float(xf.max())), lighten_rh=True, save=path)
    return null, path


@panel
def diff_null(folder, window):
    """Sign-flip null of the correlation between the fMRI and fNIRS out - in t-maps."""
    hm = head_model()
    n, x_f = diff_data('fnirs', window, hm.parcels), tmap(diff_data('fmri', window, hm.parcels))
    return _null(folder, f'out_minus_in_{window_name(window)}', n, x_f, sps.pearsonr(x_f.values, tmap(n).values).statistic)


@panel
def timecourses(folder, trial_type=None, fnirs=True, fmri=True, hbr=False):
    """
    Network time courses with bootstrap CIs, one figure per hemisphere. trial_type None: in vs out of the zone (both);
    'mnt-correct-in' / 'mnt-correct-out': one zone (zone-split GLM), coloured like one trial type.
    """
    zone = trial_type in ('mnt-correct-in', 'mnt-correct-out')
    split = trial_type is None or zone
    if trial_type is None:
        types, labels = ['mnt-correct-in', 'mnt-correct-out'], ['In the Zone - ', 'Out of the Zone - ']
        colors, mri_colors = ['royalblue', 'salmon'], ['skyblue', 'sandybrown']
        title_base = 'In vs Out of the Zone'
    else:
        types, labels, colors, mri_colors = [trial_type], [''], ['red'], ['purple']
        title_base = ('Correct Omissions, ' if zone else '') + networks.TRIAL_TYPE_TITLES[trial_type]
    shown = ('fNIRS HbO and fMRI BOLD' if fnirs and fmri else 'fMRI BOLD' if fmri else
             'fNIRS HbO and HbR' if hbr else 'fNIRS HbO')
    title_base = f'{shown}: {title_base}'
    tag = '_'.join(['zone' if split else trial_type] + ['fnirs'] * fnirs + ['fmri'] * fmri + ['HbR'] * hbr)
    hm = head_model(None if split else trial_type)
    rng = np.random.default_rng(F.seed)

    def network_data(modality):
        r = group(modality, split)
        s = dict(trial_type=types, parcel=hm.parcels)
        hrf, var = stats.to_networks(r['hrf'].sel(**s), r['variance'].sel(**s), networks.network_labels(hm.parcels, True))
        hrf, var = hrf.assign_coords(trial_type=types), var.assign_coords(trial_type=types)
        return hrf, var, stats.group_mean(hrf, var), hrf.time.values
    if fnirs:
        roi_hrf, roi_var, mu2, t = network_data('fnirs')
    if fmri:
        f_roi_hrf, f_roi_var, f_mu2, f_t = network_data('fmri')

    plt.rcParams.update({'font.size': 20, 'axes.titlesize': 22, 'axes.labelsize': 20, 'legend.fontsize': 20})
    files = []
    for hemi, side in (('LH', 'Left'), ('RH', 'Right')):
        nets = [f'{n}_{hemi}' for n in hm.kept_networks]
        title = f'{title_base} - {side} Hemisphere'
        fig, axs = plt.subplots(3, 4, figsize=[16, 12], sharex=True, gridspec_kw={'hspace': 0.45, 'wspace': 0.35})
        fig.suptitle(title, fontweight='bold')
        axs = axs.flatten()
        for ax, net in zip(axs, nets):
            if fnirs:
                norm = float(abs(mu2.sel(chromo='HbO', network=net, trial_type=types)).max())
                for color, tt, lab in zip(colors, types, labels):
                    traces = [('HbO', color, 0.25)] + ([('HbR', 'blue', 0.3)] if hbr else [])
                    for chromo, c, fill in traces:
                        s = dict(chromo=chromo, network=net, trial_type=tt)
                        plot_trace(ax, t, mu2.sel(**s).values, roi_hrf.sel(**s).values, roi_var.sel(**s).values,
                                   norm, c, f'{lab}fNIRS {chromo}', rng, B=F.bootstrap,
                                   alpha_fill=fill)
            if fmri:
                fnorm = float(abs(f_mu2.sel(network=net, trial_type=types)).max())
                for color, tt, lab in zip(mri_colors, types, labels):
                    s = dict(network=net, trial_type=tt)
                    plot_trace(ax, f_t, f_mu2.sel(**s).values.squeeze(), f_roi_hrf.sel(**s).values.squeeze(),
                               f_roi_var.sel(**s).values.squeeze(), fnorm, color, f'{lab}fMRI BOLD', rng,
                               B=F.bootstrap, alpha_fill=0.3, alpha_line=0.8)
            ax.set_title(networks.network_title(net))
            ax.axhline(0, color='k', lw=0.8, ls='--', alpha=0.4)
            ax.axvline(0, color='k', lw=0.8, ls='--', alpha=0.4)
            ax.grid(True, axis='y', ls=':', lw=0.5, alpha=0.7)
        for ax in axs[len(nets):]:
            ax.axis('off')
        fig.text(0.5, 0, 'Time (s)', ha='center', fontsize=28)
        fig.text(0.01, 0.5, 'Normalized Amplitude', va='center', rotation='vertical', fontsize=28)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, -0.1), ncol=len(h), fontsize=28, frameon=False)
        plt.tight_layout(rect=[0, 0.12, 1, 1])
        files.append(os.path.join(folder, f'timecourse_{tag}_{hemi}.png'))
        plt.savefig(files[-1], bbox_inches='tight')
    return files


# ── correlation of the fMRI and fNIRS time courses ────────────────────────────
FS, FS_TITLE = 22, 26


def pt(x):
    """(parcel x time) numpy array of a group-mean DataArray, whatever its dimension order."""
    return np.asarray(x.transpose('parcel', 'time')).real


def rowwise_corr(a, b):
    """Pearson r between a[i] and b[i] for every row (a, b: n x time)."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))


def bootstrap_network_corr_ci(f_ts, n_ts, f_var, n_var, B, alpha, rng):
    """CI of the per-network r between the fMRI and fNIRS group time courses; subjects resampled within each
    modality. Arrays are (subj, time, network)."""
    f_ts, f_var = [a.sel(subj=f_ts.notnull().any(('time', 'parcel'))) for a in (f_ts, f_var)]
    n_ts, n_var = [a.sel(subj=n_ts.notnull().any(('time', 'parcel'))) for a in (n_ts, n_var)]
    nn, nf = n_ts.sizes['subj'], f_ts.sizes['subj']
    r = np.zeros([n_ts.sizes['parcel'], B])
    for b in range(B):
        i_n, i_f = rng.choice(nn, nn), rng.choice(nf, nf)
        n_mean = stats.weighted_group_average(n_ts[i_n], n_var[i_n])[0]
        f_mean = stats.weighted_group_average(f_ts[i_f], f_var[i_f])[0]
        r[:, b] = rowwise_corr(pt(n_mean), pt(f_mean))
    return np.percentile(r, 100 * alpha / 2, axis=1), np.percentile(r, 100 * (1 - alpha / 2), axis=1)


def draw_bar_panel(ax, nets, values, sort_by, intensity, title, bar_colors, ci_lo, ci_hi,
                   show_primary_axis=True, show_secondary_axis=True, sensitivity_frac=0.35):
    """Bars of r per network sorted by `sort_by`, CI whiskers (hatched where the CI spans 0), and log10 sensitivity
    as a line on a secondary axis."""
    idx = np.argsort(sort_by)
    nets, values, inten = nets[idx], values[idx], np.asarray(intensity)[idx]
    lo, hi = ci_lo[idx], ci_hi[idx]
    x = np.arange(len(nets))
    bars = ax.bar(x, values, 0.65, color=[bar_colors[n] for n in nets], alpha=0.88, zorder=3,
                  linewidth=0.8, edgecolor='white')
    for bar, l, h in zip(bars, lo, hi):
        if l < 0 < h:
            bar.set_alpha(0.35); bar.set_hatch('///'); bar.set_edgecolor('#94A3B8')
    ax.errorbar(x, values, yerr=[np.clip(values - lo, 0, None), np.clip(hi - values, 0, None)],
                fmt='none', ecolor='#1E293B', elinewidth=1.2, capsize=4, capthick=1.2, zorder=4)
    ax.axhline(0, color='#475569', linewidth=1.0, zorder=2)
    ax.yaxis.grid(True, linewidth=0.6, linestyle='--', color='#CBD5E1', zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(show_primary_axis)
    ax.spines['bottom'].set_linewidth(0.8); ax.spines['bottom'].set_color('#475569')
    ax.tick_params(axis='y', left=show_primary_axis, labelleft=show_primary_axis, length=0, labelsize=FS)
    ax.tick_params(axis='x', length=0, labelsize=FS)
    ax.set_xticks(x)
    ax.set_xticklabels([networks.network_title(n) for n in nets], rotation=45, ha='right', fontsize=FS)
    ax.set_ylabel('Pearson r (fMRI vs. fNIRS)' if show_primary_axis else '', fontsize=FS)
    ax.set_title(title, fontweight='bold', fontsize=FS_TITLE, pad=8)
    sens = np.log10(inten)
    ax2 = ax.twinx()
    ax2.plot(x, sens, color='#0F172A', marker='o', markersize=4, linewidth=1.4, alpha=0.75, zorder=5)
    pad = 0.08 * ((np.nanmax(sens) - np.nanmin(sens)) or 1.0)
    bottom = np.nanmin(sens) - pad
    ax2.set_ylim(bottom, bottom + (np.nanmax(sens) - bottom + pad) / sensitivity_frac)
    ax2.spines['top'].set_visible(False); ax2.spines['left'].set_visible(False)
    ax2.spines['right'].set_visible(show_secondary_axis)
    ax2.tick_params(axis='y', right=show_secondary_axis, labelright=show_secondary_axis, length=0,
                    labelsize=FS, colors='#475569')
    ax2.set_ylabel('log₁₀ sensitivity' if show_secondary_axis else '', fontsize=FS, color='#475569',
                   rotation=270, labelpad=12, va='bottom')


@panel
def timecourse_correlation(folder, tt, split):
    """Pearson r between the fMRI and fNIRS group time courses: per parcel (brain) and per network (bars) -> paths."""
    plt.rcParams['font.size'] = 15
    hm = head_model(tt, split)
    s = dict(trial_type=tt, parcel=hm.parcels, chromo='HbO')
    (f_ts, f_var), (n_ts, n_var) = [[group(m, split)[k].sel(**s).squeeze(drop=True).sortby('parcel')
                                     .transpose('subj', 'time', 'parcel') for k in ('hrf', 'variance')]
                                    for m in ('fmri', 'fnirs')]
    # parcel level -> brain image
    f_mean = stats.weighted_group_average(f_ts, f_var)[0]
    n_mean = stats.weighted_group_average(n_ts, n_var)[0]
    r_parcel = rowwise_corr(pt(f_mean), pt(n_mean))
    img = n_mean.isel(time=0, drop=True).copy(data=r_parcel)
    fname = os.path.join(folder, f'timecourse_r_{tt}.png')
    render_brain_views(hm.head, parcel_to_vertex(img, hm), cmap='bwr', clim=[-1, 1],
                       title='fMRI vs fNIRS HRF time course\ncorrelation per parcel', colorbar=True, cbar_labels=('-1', '1'), cbar_unit='r',
                       save=fname, show=False)

    # network level
    f_net, n_net = stats.to_network_map(f_ts, True), stats.to_network_map(n_ts, True)
    f_net_v, n_net_v = stats.to_network_map_var(f_var, True), stats.to_network_map_var(n_var, True)
    nets = np.array([n for n in f_net.parcel.values if is_kept(hm, n)])
    order = ('subj', 'time', 'parcel')
    f_net, n_net, f_net_v, n_net_v = [a.reindex(parcel=nets).transpose(*order) for a in (f_net, n_net, f_net_v, n_net_v)]
    inten = network_sensitivity(hm, True).reindex(parcel=nets)
    f_m = stats.weighted_group_average(f_net, f_net_v)[0]
    n_m = stats.weighted_group_average(n_net, n_net_v)[0]
    r_net = rowwise_corr(pt(f_m), pt(n_m))
    lo, hi = bootstrap_network_corr_ci(f_net, n_net, f_net_v, n_net_v, F.bootstrap, 0.05, np.random.default_rng(F.seed))

    colors = networks.network_colors()
    bar_colors = {n: networks.net_color(n, colors) for n in nets}
    width = hi - lo
    lh, rh = np.array([n.endswith('_LH') for n in nets]), np.array([n.endswith('_RH') for n in nets])
    allci = np.concatenate([lo, hi])
    marg = 0.15 * (np.nanmax(allci) - np.nanmin(allci))
    fig, (a_l, a_r) = plt.subplots(1, 2, figsize=(16, 8), sharey=True, gridspec_kw={'wspace': 0.06})
    draw_bar_panel(a_l, nets[lh], r_net[lh], width[lh], inten[lh], 'Left Hemisphere', bar_colors, lo[lh], hi[lh],
                   show_primary_axis=True, show_secondary_axis=False)
    draw_bar_panel(a_r, nets[rh], r_net[rh], width[rh], inten[rh], 'Right Hemisphere', bar_colors, lo[rh], hi[rh],
                   show_primary_axis=False, show_secondary_axis=True)
    a_l.set_ylim(np.nanmin(allci) - marg, np.nanmax(allci) + marg)
    fig.suptitle('fMRI vs fNIRS HRF time-course r per network', fontweight='bold', fontsize=FS_TITLE, y=1.04)
    out = os.path.join(folder, f'timecourse_r_networks_{tt}.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    return out, fname
