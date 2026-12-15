"""
FIGS_zone_timecourses: network time courses of correct omissions, fNIRS HbO and fMRI BOLD overlaid (colours as FIG4),
A in the zone, B out of the zone (zone-split GLM, as FIG5).
"""
from _common import GAP, LETTER, WIDTH, cfg, fc, paths, save
import er_panels as er

d = paths.panels(cfg, 'FIGS_zone_timecourses')
rows, legend = [], None
for letter, tt in zip('AB', ('mnt-correct-in', 'mnt-correct-out')):
    body, leg = fc.hemi_pair(*er.timecourses(d, tt), GAP, legend='return')
    legend = legend or leg
    rows.append([(letter, body, 1.0)])
if legend is not None:                       # one shared legend under B
    rows[-1] = [('B', fc.vstack([rows[-1][0][1], legend], GAP // 2), 1.0)]
save(fc.compose_rows(rows, WIDTH, GAP, LETTER), 'FIGS_zone_timecourses')
