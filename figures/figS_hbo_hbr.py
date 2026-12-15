"""FIGS_hbo_hbr: fNIRS HbO and HbR time courses (A-C: correct omissions, commission errors, omission errors), D HbR t-maps."""
from _common import GAP, LETTER, WIDTH, F, cfg, fc, image, paths, save
import er_panels as er

TYPES = ['mnt-correct', 'mnt-incorrect', 'city-incorrect']
d = paths.panels(cfg, 'FIGS_hbo_hbr')
rows, legend = [], None
for letter, tt in zip('ABC', TYPES):
    body, leg = fc.hemi_pair(*er.timecourses(d, tt, fmri=False, hbr=True), GAP, legend='return')
    legend = legend or leg
    rows.append([(letter, body, 1.0)])
if legend is not None:                       # one shared legend under C
    rows[-1] = [('C', fc.vstack([rows[-1][0][1], legend], GAP // 2), 1.0)]
rows.append([('D' if i == 0 else '', image(er.er_map(d, 'fnirs', tt, F.er_window_peak, False, 'HbR')), 1.0)
             for i, tt in enumerate(TYPES)])
save(fc.compose_rows(rows, WIDTH, GAP, LETTER), 'FIGS_hbo_hbr')
