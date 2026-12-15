"""
FIG5a, FIG5b: correct omissions in vs out of the zone.

5a  A fNIRS / B fMRI network time courses, C fMRI-fNIRS time-course r per network, D per parcel
5b  t-maps (out, in, out - in) of fNIRS and fMRI with the null of their correlation; A: 6-8 s, B: 10-12 s
"""
from PIL import Image

from _common import GAP, LETTER, WIDTH, F, cfg, fc, image, paths, save
import er_panels as er
from gradcpt import clims

TEXT_SIZE   = 0.022                    # labels, fraction of WIDTH
NULL_WIDTH  = 0.80                     # null histograms, fraction of the column width
COL_ORDER   = ['out', 'in', 'diff']
COL_TITLES  = {'in': 'In the Zone', 'out': 'Out of the Zone', 'diff': 'Out \u2212 In'}
ROW_TITLES  = ['fNIRS HbO', 'fMRI BOLD']
NULL_TITLE  = ['fMRI vs fNIRS', 'spatial r']      # row label of the null histograms
BLOCK_PREFIX = 'Correct Omissions:'
BLOCK_TITLES = {(6, 8): 'HRF Peak Magnitude', (10, 12): 'HRF Recovery Magnitude'}
TT = ['mnt-correct-in', 'mnt-correct-out']


def headed(im, title, rel_size=0.05):
    """Image with a centred title above it."""
    t = fc.text_image(title, fc.font(rel_size * im.width))
    return fc.vstack([t, im], round(0.3 * t.height))


def block_5b(p, w, lims, letter, col_w, label_w, gap, fnt, fnt_bold, fnt_letter):
    """One window: header, column headers, fNIRS / fMRI t-map rows (each followed by its colour bars with the true limits),
    then the null of the fMRI vs fNIRS spatial correlation of each column - on a fixed column grid (columns in COL_ORDER)."""
    idx = {'in': 0, 'out': 1, 'diff': 2}
    order = [idx[c] for c in COL_ORDER]
    x0 = [label_w + gap + i * (col_w + gap) for i in range(3)]          # column left edges
    W = x0[-1] + col_w
    parts = []

    def grid_row(cells, align='center'):
        h = max(c.height for c in cells if c is not None)
        row = Image.new('RGB', (W, h), 'white')
        for x, c in zip(x0, cells):
            if c is not None:
                y = {'center': (h - c.height) // 2, 'top': 0, 'bottom': h - c.height}[align]
                row.paste(c, (x + (col_w - c.width) // 2, y))
        return row

    # header: 'A  Correct Omissions: HRF Peak Magnitude (6 - 8 seconds)'
    desc = BLOCK_TITLES.get(tuple(w), 'HRF Magnitude')
    head = [fc.text_image(letter, fnt_letter), fc.text_image(BLOCK_PREFIX, fnt_bold),
            fc.text_image(f'{desc} ({w[0]:g} \u2013 {w[1]:g} seconds)', fnt)]
    parts.append(fc.hstack(head, round(0.4 * head[1].height), valign='bottom'))
    parts.append(grid_row([fc.text_image(COL_TITLES[c], fnt_bold) for c in COL_ORDER], 'bottom'))   # column headers

    bar_h = round(0.06 * col_w)
    fmt = lambda v: f'{v:.{1}f}'
    for name, files, (lim, dlim) in zip(ROW_TITLES, [p['fnirs'], p['fmri']], [lims['fnirs'], lims['fmri']]):
        row = grid_row([fc.resize_w(fc.crop_brain_views(fc.load_rgb(files[i])), col_w) for i in order])
        row.paste(fc.text_image(name, fnt_bold), (0, 0))                 # row label, top left
        parts.append(row)
        # colour bars: jet centred under the two in / out columns, bwr under the out - in column
        jet = fc.colorbar_image(F.er_cmap, 1.3 * col_w, bar_h, fnt, labels=(fmt(-lim), fmt(lim)))
        bwr = fc.colorbar_image('bwr', 0.8 * col_w, bar_h, fnt, labels=(fmt(-dlim), fmt(dlim)))
        tcols = [k for k, c in enumerate(COL_ORDER) if c != 'diff']
        dcol = COL_ORDER.index('diff')
        cb = Image.new('RGB', (W, max(jet.height, bwr.height)), 'white')
        cb.paste(jet, (round((x0[tcols[0]] + x0[tcols[-1]] + col_w) / 2 - jet.width / 2), 0))
        cb.paste(bwr, (x0[dcol] + (col_w - bwr.width) // 2, 0))
        unit = fc.text_image('t-stat', fnt)                                  # what the colour bars show
        cb2 = Image.new('RGB', (W, cb.height + unit.height), 'white')
        cb2.paste(cb, (0, 0))
        cb2.paste(unit, (round((x0[tcols[0]] + x0[tcols[-1]] + col_w) / 2 - unit.width / 2), cb.height))
        cb2.paste(unit, (x0[dcol] + (col_w - unit.width) // 2, cb.height))
        parts.append(cb2)

    nulls = grid_row([fc.resize_w(image(p['null'][i]), NULL_WIDTH * col_w) for i in order], 'top')
    nulls.paste(fc.vstack([fc.text_image(t, fnt_bold) for t in NULL_TITLE], round(0.4 * fnt_bold.size), halign='left'), (0, 0))
    parts.append(nulls)
    return fc.vstack(parts, gap, halign='left')


d = paths.panels(cfg, 'FIG5')

# 5a
(bar_in, brain_in), (bar_out, brain_out) = (er.timecourse_correlation(d, tt, True) for tt in TT)
save(fc.compose_rows([
    [('A', fc.hemi_pair(*er.timecourses(d, fmri=False), GAP), 1.0)],
    [('B', fc.hemi_pair(*er.timecourses(d, fnirs=False), GAP), 1.0)],
    [('C', headed(image(bar_in), COL_TITLES['in']), 1.0), ('', headed(image(bar_out), COL_TITLES['out']), 1.0)],
    [('D', headed(image(brain_in), COL_TITLES['in']), 1.0), ('', headed(image(brain_out), COL_TITLES['out']), 1.0)]], WIDTH, GAP, LETTER), 'FIG5a')

# 5b
fnt, fnt_bold = fc.font(TEXT_SIZE * WIDTH), fc.font(TEXT_SIZE * WIDTH, bold=True)
label_w = max(fc.text_image(t, fnt_bold).width for t in ROW_TITLES + NULL_TITLE)
col_w = (WIDTH - 2 * GAP - label_w - 3 * GAP) // 3
blocks = []
for letter, w in zip('AB', (F.er_window_peak, F.er_window_recovery)):
    p = {m: [er.er_map(d, m, tt, w, True) for tt in TT] + [er.diff_map(d, m, w)] for m in ('fnirs', 'fmri')}
    p['null'] = [er.map_correlation(d, tt, w, True, scatter=False)[0] for tt in TT] + [er.diff_null(d, w)]
    lims = {m: (clims.er_limit(cfg, m, w, True), clims.diff_limit(cfg, m, w)) for m in ('fnirs', 'fmri')}
    blocks.append(block_5b(p, w, lims, letter, col_w, label_w, GAP, fnt, fnt_bold, fc.font(LETTER * WIDTH, bold=True)))
save(fc.pad(fc.vstack(blocks, 3 * GAP, halign='left'), GAP, GAP, GAP, GAP), 'FIG5b')
