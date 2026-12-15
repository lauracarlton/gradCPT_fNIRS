"""FIG7: fMRI out - in of the zone t-maps (correct omissions), FDR-thresholded, at two windows with one colour limit."""
from _common import WIDTH, F, cfg, fc, paths, save
import er_panels as er
from gradcpt import clims

windows = [F.er_window_peak, F.er_window_recovery]
limit = max(clims.diff_limit(cfg, 'fmri', w) for w in windows)
d, gap = paths.panels(cfg, 'FIG7'), round(0.03 * WIDTH)
fnt, bold = fc.font(0.024 * WIDTH), fc.font(0.024 * WIDTH, bold=True)
col_w = (WIDTH - 3 * gap) // 2
cols = [fc.vstack([fc.text_image(f'{w[0]:g}\u2013{w[1]:g} s', bold),
                   fc.resize_w(fc.crop_brain_views(fc.load_rgb(er.diff_map(d, 'fmri', w, limit=limit, fdr=True))), col_w)], gap // 2)
        for w in windows]
bar = fc.colorbar_image('bwr', 0.55 * col_w, 0.045 * col_w, fnt)          # labelled - max / max; both maps use the same limit
header = fc.text_image(f'fMRI BOLD, Correct Omissions: Out \u2212 In of the Zone t-stat, FDR q < {F.fdr_alpha:g}', bold)
unit = fc.text_image('t-stat', fnt)
save(fc.pad(fc.vstack([header, fc.hstack(cols, gap, valign='top'), bar, unit], gap // 2), gap, gap, gap, gap), 'FIG7')
