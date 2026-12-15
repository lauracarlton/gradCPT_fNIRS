"""
FIG2: A example VTC, B performance in vs out of the zone (fNIRS and fMRI).   FIGS_behaviour_totals: whole-run performance.
"""
import os

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, ttest_rel

from _common import GAP, LETTER, WIDTH, F, cfg, fc, image, panel, paths, plt, save
from gradcpt.behavior import in_zone, smooth_vtc
from gradcpt.performance import subject_means

FNIRS_COLORS = ['#1a5fa8', '#d4600a']       # in / out of the zone
FMRI_COLORS  = ['#7ab8e8', '#f5ac6e']
TOTAL_COLORS = ['red', 'purple']            # fNIRS, fMRI
BAR_WIDTH, GROUP_GAP = 0.18, 0.08
metric_names  = ['CE', 'OE', 'RT']
metric_titles = ['Commission\nError Rate', 'Omission\nError Rate', 'Mean Reaction\nTime (s)']

d = paths.panels(cfg, 'FIG2')
df_fnirs, df_fmri = subject_means(cfg, 'fnirs'), subject_means(cfg, 'fmri')
print(len(df_fnirs), 'fNIRS and', len(df_fmri), 'fMRI subjects')


def sig_stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'


def add_sig_bar(ax, x1, x2, y, p, h=0.015):
    """Significance bracket with stars above two bars."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.2, color='k')
    ax.text((x1 + x2) / 2, y + h, sig_stars(p), ha='center', va='bottom')


def style_axis(ax, title, group_x, group_labels):
    ax.set_ylabel(title)
    ax.set_xticks([])
    for x, lab in zip(group_x, group_labels):
        ax.text(x, -0.06, lab, transform=ax.get_xaxis_transform(), ha='center', va='top',
                color='#333333', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


@panel
def example_vtc(path):
    plt.rcParams['font.size'] = 16
    events = pd.read_csv(paths.raw_events(cfg, F.example_subject, F.example_run), sep='\t')
    onsets, smoothed = events['onset'], smooth_vtc(cfg, events['VTC'])
    zone = in_zone(smoothed)
    fig, ax = plt.subplots(1, 1, figsize=[15, 5])
    ax.plot(onsets, events['VTC'], color='gray', label='VTC raw')
    ax.plot(onsets, np.where(zone, smoothed, np.nan), color='blue', lw=10, label='VTC smoothed (in)')
    ax.plot(onsets, np.where(~zone, smoothed, np.nan), color='orange', lw=10, label='VTC smoothed (out)')
    ax.axhline(np.median(smoothed), ls='--', color='black', lw=2, label='Median VTC')
    ax.set_xlabel('Time (s)')
    ax.legend()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    return path


@panel
def zone_bars(path):
    """In vs out of the zone (paired t-test within each modality)."""
    plt.rcParams['font.size'] = 22
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), constrained_layout=True)
    x0 = 0
    x1 = x0 + BAR_WIDTH
    x2 = x1 + BAR_WIDTH + GROUP_GAP
    x3 = x2 + BAR_WIDTH

    for ax, title, metric in zip(axes, metric_titles, metric_names):
        col_z, col_nz = metric + '_Z', metric + '_NZ'
        means = [df_fnirs[col_z].mean(), df_fnirs[col_nz].mean(), df_fmri[col_z].mean(), df_fmri[col_nz].mean()]
        sems  = [df_fnirs[col_z].sem(),  df_fnirs[col_nz].sem(),  df_fmri[col_z].sem(),  df_fmri[col_nz].sem()]
        ax.bar([x0, x1, x2, x3], means, width=BAR_WIDTH, yerr=sems, capsize=5,
               color=FNIRS_COLORS + FMRI_COLORS, alpha=0.85, edgecolor='k', linewidth=0.8)

        y_max = max(m + s for m, s in zip(means, sems))
        step = y_max * 0.08
        for df, xa, xb, name in [(df_fnirs, x0, x1, 'fNIRS'), (df_fmri, x2, x3, 'fMRI')]:
            paired = df[[col_z, col_nz]].dropna()
            t, p = ttest_rel(paired[col_nz], paired[col_z])
            add_sig_bar(ax, xa, xb, y_max + step * 0.5, p, h=step * 0.4)
            n = paired[[col_nz, col_z]].dropna().shape[0]
            df = n - 1
            print(f'{metric} {name}: t = {t:.3e}, p = {p:.3e}, df = {df}')

        style_axis(ax, title, [(x0 + x1) / 2, (x2 + x3) / 2], ['fNIRS', 'fMRI'])
        ax.set_xlim(-BAR_WIDTH, x3 + BAR_WIDTH * 2)

    fig.legend(handles=[mpatches.Patch(color=FNIRS_COLORS[0], alpha=0.85, label='fNIRS - In the Zone'),
                        mpatches.Patch(color=FMRI_COLORS[0],  alpha=0.85, label='fMRI - In the Zone'),
                        mpatches.Patch(color=FNIRS_COLORS[1], alpha=0.85, label='fNIRS - Out of the Zone'),
                        mpatches.Patch(color=FMRI_COLORS[1],  alpha=0.85, label='fMRI - Out of the Zone')],
               loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.text(0.5, -0.12, '* p<0.05    ** p<0.01   *** p<0.001', ha='center', va='top', fontsize=13, color='#333333')   # under the legend
    fig.suptitle('In the Zone vs Out of the Zone: fNIRS and fMRI cohorts', fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    return path


@panel
def total_bars(path):
    """Whole-run performance, fNIRS vs fMRI (Welch t-test)."""
    plt.rcParams['font.size'] = 22
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), constrained_layout=True)
    x0, x1 = 0, BAR_WIDTH + GROUP_GAP

    for ax, title, metric in zip(axes, metric_titles, metric_names):
        means = [df_fnirs[metric].mean(), df_fmri[metric].mean()]
        sems  = [df_fnirs[metric].sem(),  df_fmri[metric].sem()]
        print(f'{metric}: fNIRS {means[0]:.3f} +/- {sems[0]:.3f} (range {df_fnirs[metric].min():.2f}-{df_fnirs[metric].max():.2f});  '
              f'fMRI {means[1]:.3f} +/- {sems[1]:.3f} (range {df_fmri[metric].min():.2f}-{df_fmri[metric].max():.2f})')
        ax.bar([x0, x1], means, width=BAR_WIDTH, yerr=sems, capsize=5,
               color=TOTAL_COLORS, alpha=0.7, edgecolor='k', linewidth=0.8)

        y_max = max(m + s for m, s in zip(means, sems))
        step = y_max * 0.08
        _, p = ttest_ind(df_fnirs[metric].dropna(), df_fmri[metric].dropna(), equal_var=False)   # Welch
        add_sig_bar(ax, x0, x1, y_max + step * 2, p, h=step * 0.4)
        style_axis(ax, title, [x0, x1], ['fNIRS', 'fMRI'])

    fig.text(0.5, -0.08, '* p<0.05    ** p<0.01   *** p<0.001', ha='center', va='top', fontsize=13, color='#333333')   # under the axes
    fig.suptitle('Whole-run performance: fNIRS vs fMRI cohorts', fontweight='bold', y=1.08)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    return path


save(fc.compose_rows([[('A', image(example_vtc(os.path.join(d, 'example_vtc.png'))), 1.0)],
                      [('B', image(zone_bars(os.path.join(d, 'zone.png'))), 1.0)]], WIDTH, GAP, LETTER), 'FIG2')
totals = image(total_bars(os.path.join(d, 'totals.png')))
save(fc.pad(fc.resize_w(totals, WIDTH - 2 * GAP), GAP, GAP, GAP, GAP), 'FIGS_behaviour_totals')
