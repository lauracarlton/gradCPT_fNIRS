"""
FIG1: A task and B probe (drawn by hand, assets/fig1_AB.svg), C probe sensitivity, D parcellation and networks,
E kept parcels per network and their coverage per subject, F subjects contributing to each parcel.
"""
import base64
import io as bytesio
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import ndimage

import cedalion.data
from _common import DPI, GAP, LETTER, WIDTH, cfg, fc, head_model, image, panel, paths, plt, save
from gradcpt import coverage, networks
from gradcpt.config import REPO
from gradcpt.plotting import render_brain_views

out = paths.panels(cfg, 'FIG1') + os.sep
hm = head_model()
d = coverage.subjects_per_parcel(cfg)
SUBJ = list(d)
N, MIN, THR = len(SUBJ), cfg.coverage.min_subjects, cfg.selection.min_network_parcels
d['n_subjects'] = d[SUBJ].sum(axis=1)
d['kept'] = d['n_subjects'] >= MIN
col = networks.network_colors()
RED, GREY = '#DC2626', '#94A3B8'
ORDER = ['VisCent', 'VisPeri', 'SomMotA', 'SomMotB', 'DorsAttnA', 'DorsAttnB', 'SalVentAttnA', 'SalVentAttnB', 'LimbicB',
         'LimbicA', 'ContC', 'ContA', 'ContB', 'TempPar', 'DefaultC', 'DefaultA', 'DefaultB']          # legend order
# panels A / B
AB_SPLIT, AB_WIDTH = 0.533, 0.62       # A / B split (fraction of the svg height); width, fraction of WIDTH
AB_FONT, AB_BG_TOL, AB_RENDER = 'DejaVu Sans', 10, 2


def crop(img, pad=10):
    """Trim the white margin around the composed views."""
    nz = np.where((img[..., :3] < 250).any(axis=2))
    y0, y1, x0, x1 = nz[0].min(), nz[0].max(), nz[1].min(), nz[1].max()
    return img[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad]


def brain_panel(img, title, name, colorbar=None):
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.imshow(crop(img))
    ax.axis('off')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=4)
    if colorbar:
        cax = ax.inset_axes([0.2, -0.12, 0.6, 0.05])
        cb = fig.colorbar(ScalarMappable(Normalize(*colorbar), cmap='jet'), cax=cax, orientation='horizontal')
        cb.set_ticks([colorbar[0], 0, colorbar[1]])
        cb.ax.tick_params(labelsize=10)
    fig.savefig(out + name, dpi=300, bbox_inches='tight')


def brain(scalars, **kw):
    return render_brain_views(hm.head, scalars, distance=350, window=(600, 600), **kw)


@panel
def sensitivity_and_parcellation():
    sens = hm.Adot_brain.sel(wavelength=hm.wavelength).sum('channel')
    brain_panel(brain(np.log10(sens), cmap='jet', clim=[-3, 1]), r'Probe sensitivity (log$_{10}$, %d nm)' % hm.wavelength,
                'C_sensitivity.png', colorbar=[-3, 1])
    rgb = cedalion.data.get_icbm152_headmodel_files().load_parcel_colors()
    brain_panel(brain([rgb.get(p, [255, 255, 255]) for p in hm.vertex_parcels], rgb=True),
                'Schaefer 17-network parcellation', 'D_parcellation.png')
    fig, ax = plt.subplots(figsize=(6, 1.6)); ax.axis('off')
    ax.legend([Line2D([], [], marker='s', ls='', ms=9, mfc=col[n], mec='none') for n in ORDER],
              [networks.NETWORK_TITLES[n] for n in ORDER], loc='center', ncol=3, frameon=False,
              fontsize=10, columnspacing=1, handletextpad=.2)
    fig.savefig(out + 'D_legend.png', dpi=300, bbox_inches='tight'); plt.close(fig)


@panel
def subjects_per_parcel():
    BINS = [(MIN, 14), (15, 19), (20, N - 1), (N, N)]
    BCOL = plt.get_cmap('viridis')(np.linspace(.05, .95, len(BINS)))
    LAB = [f'{a}–{b}' if a != b else f'{a} (all)' for a, b in BINS]
    code = pd.Series(np.nan, index=d.index)
    for i, (a, b) in enumerate(BINS):
        code[d.kept & d.n_subjects.between(a, b)] = i
    img = pd.Series(hm.vertex_parcels).map(code).to_numpy(float)
    im = crop(render_brain_views(hm.head, img, cmap=ListedColormap(BCOL), clim=(-.5, len(BINS) - .5), window=(600, 600),
                                 distance=350, nan_color='white'))
    n_in = [int((code == i).sum()) for i in range(len(BINS))]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.imshow(im); ax.axis('off'); ax.set_title('Subjects contributing to each parcel', fontsize=13, fontweight='bold', pad=4)
    h = [Patch(facecolor=c, label=f'{l}  ({n} parcels)') for c, l, n in zip(BCOL, LAB, n_in)]
    h.append(Patch(facecolor='white', edgecolor='#475569', label=f'Excluded: <{MIN} subjects'))
    fig.savefig(out + 'F_subjects.png', dpi=300, bbox_inches='tight'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, .8)); ax.axis('off')
    ax.legend(handles=h, loc='center', ncol=2, frameon=False, fontsize=10, columnspacing=1.2, handlelength=1.5)
    fig.savefig(out + 'F_legend.png', dpi=300, bbox_inches='tight'); plt.close(fig)


@panel
def network_coverage():
    rng = np.random.default_rng(1)          # jitter of the dots
    d['net'] = [networks.network_label(p, False) for p in d.index]
    k = d[d.kept]
    per = k.groupby('net')[SUBJ].sum()                          # kept parcels each subject contributes
    cnt = hm.network_counts.sort_values('n_kept', kind='stable')
    nets, tot, ker, ok = list(cnt.index), cnt.n_total.to_numpy(), cnt.n_kept.to_numpy(), cnt.kept.to_numpy()
    x = np.arange(len(nets))


    def bars(ax):
        for i, n in enumerate(nets):
            c = col[n] if ok[i] else GREY
            ax.bar(i, tot[i], .72, color=c, alpha=.22, zorder=2)
            ax.bar(i, ker[i], .72, color=c, alpha=.9 if ok[i] else .6, zorder=3, hatch=None if ok[i] else '///', edgecolor='white', lw=.6)
            ax.text(i, tot[i] + 1.2, f'{ker[i]}/{tot[i]}', ha='center', va='bottom', rotation=90, fontsize=13, color='k' if ok[i] else '#64748B')
        ax.axhline(THR, color=RED, ls='--', lw=1.3, zorder=1.5)
        ax.yaxis.grid(True, lw=.6, ls='--', color='#CBD5E1', zorder=0); ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0, labelsize=14)
        ax.set_ylabel('Number of parcels', fontsize=16)


    def xlabels(ax):
        ax.set_xticks(x)
        ax.set_xticklabels([networks.network_title(n) for n in nets],
                           rotation=45, ha='right', fontsize=14, rotation_mode='anchor')
        for t, o in zip(ax.get_xticklabels(), ok):
            t.set_color('k' if o else GREY)


    leg = [Patch(facecolor='#475569', alpha=.9, label=f'Kept parcels (≥{MIN} subjects)'), Patch(facecolor='#475569', alpha=.22, label='All parcels in network'),
           Patch(facecolor=GREY, hatch='///', alpha=.6, label='Network excluded'), Line2D([], [], color=RED, ls='--', label=f'Threshold (≥{THR} kept)')]
    dleg = Line2D([], [], marker='o', ls='', color='#111827', mec='white', ms=6, label='One subject')
    mleg = Line2D([], [], color='k', lw=2.5, label='Median subject')

    # E
    fig, (ax, a2) = plt.subplots(2, 1, figsize=(9.4, 8.9), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1], hspace=.08))
    bars(ax); ax.set_ylim(0, tot.max() * 1.62); ax.set_yticks(range(0, 61, 10))
    ax.set_title('Kept parcels per network (top)\nand coverage per subject (bottom)', fontsize=17, fontweight='bold')
    ax.legend(handles=leg, frameon=False, fontsize=12.5, loc='upper left', ncol=2, columnspacing=1, handlelength=1.6, bbox_to_anchor=(-.02, 1.02))
    for i, n in enumerate(nets):
        if ok[i]:
            v = 100 * per.loc[n].to_numpy(float) / ker[i]
            a2.scatter(i + rng.uniform(-.26, .26, N), v, s=26, color=col[n], edgecolor='k', linewidth=.45, alpha=.9, zorder=4)
            a2.plot([i - .36, i + .36], [np.median(v)] * 2, color='k', lw=2.5, zorder=5)
    a2.set_ylim(-3, 105); a2.set_yticks([0, 25, 50, 75, 100]); a2.yaxis.grid(True, lw=.6, ls='--', color='#CBD5E1'); a2.set_axisbelow(True)
    a2.spines[['top', 'right', 'left']].set_visible(False); a2.tick_params(length=0, labelsize=14)
    a2.set_ylabel('% of kept parcels\ncovered, per subject', fontsize=16); xlabels(a2)
    a2.legend(handles=[dleg, mleg], frameon=False, fontsize=13, loc='lower left')
    fig.savefig(out + 'E_networks.png', dpi=300, bbox_inches='tight'); plt.close(fig)


def whiten_background(match):
    """re.sub callback for an embedded jpeg: make a uniform, non-white background connected to the image border white
    (the grey box behind the head); other images are returned unchanged."""
    a = np.asarray(fc.load_rgb(bytesio.BytesIO(base64.b64decode(match.group(1))))).copy()
    corners = a[[0, 0, -1, -1], [0, -1, 0, -1]].astype(int)
    if np.ptp(corners, axis=0).max() > AB_BG_TOL or corners.min() > 250:
        return match.group(0)
    labels, _ = ndimage.label(np.abs(a.astype(int) - corners[0]).max(2) <= AB_BG_TOL)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    a[np.isin(labels, border[border > 0])] = 255
    buf = bytesio.BytesIO()
    fc.Image.fromarray(a).save(buf, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def load_ab(path):
    """Rasterise the A / B svg and return (panel A, panel B), both trimmed."""
    with open(path, encoding='utf-8') as f:
        svg = f.read()
    svg = re.sub(r'font-family="[^"]*"', f'font-family="{AB_FONT}"', svg)
    svg = re.sub(r'data:image/jpeg;base64,([^"]*)', whiten_background, svg)
    # the substitute font is wider than Aptos: widen the canvas so labels are not cut off at its right edge (no viewBox)
    head = re.match(r'(.*?<svg\b[^>]*?\bwidth=")([\d.]+)("[^>]*>)', svg, re.S)
    if head is None or 'viewBox' in head.group(0):
        sys.exit(f'[error] {path}: expected an <svg> with a width and no viewBox')
    svg = head.group(1) + str(round(1.3 * float(head.group(2)))) + head.group(3) + svg[head.end():]
    exe = shutil.which('rsvg-convert') or os.path.join(sys.prefix, 'bin', 'rsvg-convert')
    png = subprocess.run([exe, '--unlimited', '-b', 'white', '-z', str(AB_RENDER)], input=svg.encode(),
                         stdout=subprocess.PIPE, check=True).stdout
    im = fc.load_rgb(bytesio.BytesIO(png))
    y = round(AB_SPLIT * im.height)
    if fc.content_mask(im.crop((0, y - 5, im.width, y + 5))).any():
        sys.exit(f'[error] {path}: AB_SPLIT = {AB_SPLIT} cuts through content')
    return fc.trim(im.crop((0, 0, im.width, y))), fc.trim(im.crop((0, y, im.width, im.height)))


def with_legend(brain_name, legend_name, width):
    leg = image(out + legend_name)
    im = fc.resize_w(image(out + brain_name), width)
    return fc.vstack([im, leg], round(0.02 * width))


sensitivity_and_parcellation()
subjects_per_parcel()
network_coverage()
w_leg = image(out + 'D_legend.png').width          # both legends at the same scale
left = [('C', image(out + 'C_sensitivity.png')), ('E', image(out + 'E_networks.png'))]
right = [('D', with_legend('D_parcellation.png', 'D_legend.png', w_leg)), ('F', with_legend('F_subjects.png', 'F_legend.png', w_leg))]
m = round(LETTER * WIDTH * 1.25)
wc = (WIDTH - 3 * GAP - 2 * m) // 2    # equal columns, so C, D, E and F are the same width
cols = [[(L, fc.resize_w(im, w)) for L, im in col] for col, w in ((left, wc), (right, wc))]
H = max(sum(m + im.height for _, im in col) + GAP for col in cols)
# A above B, same width, centred across the figure
top = [(L, fc.resize_w(im, AB_WIDTH * WIDTH)) for L, im in zip('AB', load_ab(os.path.join(REPO, 'assets', 'fig1_AB.svg')))]
y0 = GAP + sum(m + im.height + GAP for _, im in top)       # start of the C-F columns
canvas = fc.Image.new('RGB', (WIDTH, y0 + H + GAP), 'white')
draw, fnt, x = fc.ImageDraw.Draw(canvas), fc.font(LETTER * WIDTH, bold=True), GAP
y = GAP
for L, im in top:
    x_im = (WIDTH - im.width) // 2     # letter at the image corner, as the panels below
    canvas.paste(im, (x_im, y + m)); draw.text((x_im - m, y), L, fill='black', font=fnt)
    y += m + im.height + GAP
for col in cols:
    y, sp = y0, H - sum(m + im.height for _, im in col)
    for L, im in col:
        canvas.paste(im, (x + m, y + m)); draw.text((x, y), L, fill='black', font=fnt)
        y += m + im.height + sp
    x += m + col[0][1].width + GAP
save(canvas, 'FIG1')
