"""
Brain-surface rendering (pyvista, off screen) and the plot helpers shared by the figure scripts.

`render_brain_views` paints a per-vertex image on the cortical surface from five views and composes them
(left / superior / right over anterior / posterior); `parcel_to_vertex` turns a per-parcel DataArray into
that per-vertex image.
"""
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import scipy.stats as stats
import xarray as xr

import cedalion.dataclasses as cdc

from .networks import base_network, net_color, network_labels, network_title
from .stats import bootstrap_ci

pv.set_jupyter_backend('static')


BRAIN_VIEWS = {
    'superior':  [0, 0, 1],
    'left':      [-1, 0, 0],
    'right':     [1, 0, 0],
    'anterior':  [0, 1, 0],
    'posterior': [0, -1, 0],
}


def brain_surface(head):
    """pyvista mesh of the brain surface and its centroid."""
    surf = pv.wrap(cdc.VTKSurface.from_trimeshsurface(head.brain).mesh)
    return surf, np.mean(surf.points, axis=0)


def parcel_to_vertex(values, hm):
    """
    Paint a per-parcel DataArray onto the Adot_brain vertices (NaN where no value).

    `values` must be 1-D over 'parcel' (select chromo / trial type first).
    """
    img = xr.DataArray(np.full(len(hm.Adot_brain.vertex), np.nan), dims=['vertex'],
                       coords={'parcel': ('vertex', hm.vertex_parcels)})
    vals = values.pint.dequantify() if hasattr(values, 'pint') and values.pint.units is not None else values
    for pp in vals.parcel.values:
        if pp == 'scalp':
            continue
        img.loc[hm.vertex_parcels == pp] = float(np.real(vals.sel(parcel=pp).squeeze()))
    return img


VIEW_LAYOUT = {'left': (0, 0.0), 'superior': (0, 1.0), 'right': (0, 2.0),
               'anterior': (1, 0.5), 'posterior': (1, 1.5)}


def compose_views(images, layout=VIEW_LAYOUT, background=255):
    """
    Tile per-view renders (dict view -> HxWx3 uint8) into one image following `layout`:
    left / superior / right on top, anterior / posterior centred underneath.
    """
    if len(images) == 1:
        return next(iter(images.values()))
    h, w = next(iter(images.values())).shape[:2]
    pos = {v: layout[v] for v in images}
    n_rows = int(max(r for r, _ in pos.values())) + 1
    n_cols = max(c for _, c in pos.values()) + 1
    canvas = np.full((n_rows * h, int(np.ceil(n_cols * w)), 3), background, dtype=np.uint8)
    for view, img in images.items():
        r, c = pos[view]
        y, x = int(r * h), int(round(c * w))
        canvas[y:y + h, x:x + w] = img[..., :3]
    return canvas


def views_figure(composed, cmap=None, clim=None, title=None, colorbar=False,
                 cbar_labels=('- max', 'max'), font_size=20, dpi=100, cbar_unit=None):
    """
    Matplotlib figure of a composed multi-view image with an optional title (below
    the brains) and a horizontal colour bar labelled at its two ends.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    h, w = composed.shape[:2]
    img_in = (w / dpi, h / dpi)
    n_title = (title.count('\n') + 1) if title else 0
    title_in = n_title * font_size * 1.6 / 72 if title else 0
    cbar_in = 0.8 * font_size / 20 if colorbar else 0
    fig_h = img_in[1] + title_in + cbar_in
    fig = plt.figure(figsize=(img_in[0], fig_h), dpi=dpi)

    ax = fig.add_axes([0, 1 - img_in[1] / fig_h, 1, img_in[1] / fig_h])
    ax.imshow(composed); ax.axis('off')
    if title:
        fig.text(0.5, (cbar_in + title_in / 2) / fig_h, title, ha='center', va='center', fontsize=font_size)
    if colorbar:
        bar_h = 0.28 * cbar_in / fig_h
        cax = fig.add_axes([0.24, 0.45 * cbar_in / fig_h, 0.52, bar_h])
        fig.colorbar(ScalarMappable(norm=Normalize(*clim), cmap=cmap), cax=cax, orientation='horizontal')
        cax.set_xticks([])
        for xpos, lab in [(0.24, cbar_labels[0]), (0.76, cbar_labels[1])]:     # centred under the bar ends
            fig.text(xpos, 0.40 * cbar_in / fig_h, lab, ha='center', va='top', fontsize=font_size * 0.9)
        if cbar_unit:                                                          # what the colour bar shows, centred
            fig.text(0.5, 0.40 * cbar_in / fig_h, cbar_unit, ha='center', va='top', fontsize=font_size * 0.9)
    return fig


def render_brain_views(head, scalars, cmap='jet', clim=None, save=None, show=False,
                       views=BRAIN_VIEWS, distance=350, window=(300, 300), rgb=False,
                       nan_color=(0.9, 0.9, 0.9), title=None, colorbar=False,
                       cbar_labels=('- max', 'max'), font_size=30, cbar_unit=None):
    """
    Off-screen renders of the brain surface from several viewpoints.

    scalars  : per-vertex values (or, with rgb=True, a list of RGB triples)
    save     : output path. With '{view}' in it, one file per view is written
               (savedir + 'img_{view}.png'); without it, all views are composed into a
               single image (savedir + 'img.png') - see `compose_views`.
    show     : display the composed image (matplotlib), for interactive sessions
    title    : text placed under the views (use '\n' for two lines)
    colorbar : add a horizontal colour bar for `cmap` / `clim` under the title,
               labelled `cbar_labels` at its ends (ignored with rgb=True)

    Returns the composed image as an HxWx3 uint8 array.
    """
    surf, centroid = brain_surface(head)
    mesh_kw = dict(smooth_shading=True)
    if rgb:
        surf['scalars'] = scalars
        mesh_kw.update(scalars='scalars', rgb=True, opacity=1)
    else:
        mesh_kw.update(scalars=np.asarray(scalars), cmap=cmap, clim=clim, show_scalar_bar=False,
                       nan_color=nan_color, interpolate_before_map=False)
    images = {}
    for view, direction in views.items():
        p = pv.Plotter(shape=(1, 1), window_size=list(window), off_screen=True)
        p.subplot(0, 0)
        p.add_mesh(surf, **mesh_kw)
        p.camera_position = [centroid + np.array(direction) * distance, centroid,
                             [0, 1, 0] if view == 'superior' else [0, 0, 1]]
        images[view] = p.screenshot(return_img=True)
        if save and '{view}' in save:
            p.screenshot(save.format(view=view))
        p.close()

    composed = compose_views(images)
    decorated = bool(title) or (colorbar and not rgb)
    if (save and '{view}' not in save) or show:
        if decorated:
            fig = views_figure(composed, cmap=cmap, clim=clim, title=title,
                               colorbar=colorbar and not rgb, cbar_labels=cbar_labels, font_size=font_size,
                               cbar_unit=cbar_unit)
        else:
            fig, ax = plt.subplots(figsize=(composed.shape[1] / 100, composed.shape[0] / 100), dpi=100)
            fig.subplots_adjust(0, 0, 1, 1); ax.imshow(composed); ax.axis('off')
        if save and '{view}' not in save:
            fig.savefig(save, dpi=400)
        if show:
            plt.show()
        else:
            plt.close(fig)
    return composed


def plot_trace(ax, t, mu, x, var, norm, color, label, rng, B=1000, alpha_ci=0.05,
               lw=4, alpha_fill=0.25, alpha_line=1.0):
    """Group-mean line plus bootstrap CI band, both divided by `norm`."""
    ci_lo, ci_hi = bootstrap_ci(x, var, B=B, alpha=alpha_ci, rng=rng)
    ax.plot(t, mu / norm, color=color, alpha=alpha_line, linewidth=lw, label=label)
    ax.fill_between(t, ci_lo / norm, ci_hi / norm, alpha=alpha_fill, color=color)


def format_p(p):
    """p-value text: fixed-point (3 decimals) unless p < 0.001, then scientific."""
    return f'{p:.2e}' if p < 1e-3 else f'{p:.3f}'


def plot_null_distribution(null, observed, title, sided, save, figsize=(5, 5)):
    """Histogram of a permutation null with the observed r and its p-value ('one' / 'two' sided, stats.permutation_p)."""
    from .stats import permutation_p
    p = permutation_p(null, observed, sided)
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    stat = f'R = {observed:.3f}', f'p = {format_p(p)} ({sided}-sided)'
    ax.set_title('\n'.join(([title] if title else []) + list(stat)), fontsize=20)      # title, R, p: one per line
    ax.hist(null, bins=100)
    ax.axvline(observed, color='k', ls='--')
    ax.tick_params(labelsize=16)
    fig.savefig(save, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return p


def network_scatter(x_parcel, y_parcel, x_net, y_net, networks, split_hemi, colors,
                    r_network, r_parcel, xlabel='fMRI t-stat', ylabel='fNIRS t-stat',
                    x_line=(-3, 8), lighten_rh=True, save=None):
    """
    fNIRS-vs-fMRI scatter: parcel cloud, network centroids, LH-RH connectors and a
    regression line through the centroids.

    x_parcel, y_parcel : parcel-level DataArrays (same parcel order)
    x_net, y_net       : network-level values, in the order of `networks`
    """
    net_col = {n: net_color(n, colors, lighten_rh=lighten_rh) for n in networks}
    x_net, y_net = np.asarray(x_net), np.asarray(y_net)
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    parcel_nets = np.array(network_labels(x_parcel.parcel.values, split_hemi))
    for net in networks:
        m = parcel_nets == net
        if m.any():
            ax.scatter(x_parcel.values[m], y_parcel.values[m], color=net_col[net],
                       s=30, alpha=0.25, edgecolors='none', zorder=2)
    for i, net in enumerate(networks):
        ax.scatter(x_net[i], y_net[i], color=net_col[net], s=120, alpha=0.95,
                   edgecolors='white', linewidths=0.8, zorder=4)

    if split_hemi:
        lh = {base_network(n): i for i, n in enumerate(networks) if n.endswith('_LH')}
        rh = {base_network(n): i for i, n in enumerate(networks) if n.endswith('_RH')}
        for base in sorted(set(lh) & set(rh)):        # sorted: deterministic draw order
            li, ri = lh[base], rh[base]
            ax.annotate('', xy=(x_net[ri], y_net[ri]), xytext=(x_net[li], y_net[li]),
                        arrowprops=dict(arrowstyle='-', color=colors[base], lw=1.0, alpha=0.45),
                        zorder=3)

    ax.axhline(0, color='#b0bec8', lw=0.8, ls=':', zorder=1)
    ax.axvline(0, color='#b0bec8', lw=0.8, ls=':', zorder=1)
    slope, intercept, _, _, _ = stats.linregress(x_net, y_net)
    xs = np.linspace(x_line[0], x_line[1], 100)
    ax.plot(xs, slope * xs + intercept, color='#334155', lw=1.5, ls='--', zorder=2)
    ax.text(0.97, 0.05, f'network: r = {r_network:.2f}\nparcel: r = {r_parcel:.2f}',
            transform=ax.transAxes, ha='right', va='bottom',
            bbox=dict(facecolor='white', edgecolor='#e2e8f0', boxstyle='round,pad=0.3'))

    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(True, lw=0.7, color='#edf0f4'); ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)

    base_nets = sorted(set(base_network(n) for n in networks))
    patches = [mpatches.Patch(color=colors[bn], label=network_title(bn)) for bn in base_nets]
    if split_hemi:
        patches.append(mpatches.Patch(facecolor='#FFFFFF', label='● LH  ○ RH (lighter)'))
    ax.legend(handles=patches, bbox_to_anchor=(1.05, 1), ncol=2, frameon=True, framealpha=0.9,
              loc='upper left', borderpad=0.6, handlelength=1, handleheight=1)
    if save:
        plt.savefig(save, dpi=300, bbox_inches='tight')
    return fig, ax
