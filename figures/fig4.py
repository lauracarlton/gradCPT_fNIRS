"""
FIG4 (correct omissions), FIGS_commission_errors, FIGS_omission_errors: evoked responses, fMRI vs fNIRS.

    A  network time courses   B  fMRI-fNIRS time-course r per network   C  ... per parcel
    D  fNIRS HbO t-map        E  fMRI t-map       F  their correlation (scatter)    G  sign-flip null
"""
from _common import GAP, LETTER, WIDTH, F, cfg, fc, image, paths, save
import er_panels as er

FIGURES = {'FIG4': 'mnt-correct', 'FIGS_commission_errors': 'mnt-incorrect', 'FIGS_omission_errors': 'city-incorrect'}

for name, tt in FIGURES.items():
    d, w = paths.panels(cfg, name), F.er_window_peak
    ts = er.timecourses(d, tt)
    bars, r_brain = er.timecourse_correlation(d, tt, False)
    null, scatter = er.map_correlation(d, tt, w, False)
    layout = [[('A', fc.hemi_pair(*ts, GAP), 1.0)],
              [('B', image(bars), 1.0), ('C', image(r_brain), 1.0)],
              [('D', image(er.er_map(d, 'fnirs', tt, w, False)), 1.0), ('E', image(er.er_map(d, 'fmri', tt, w, False)), 1.0)]]
    top = fc.compose_rows(layout, WIDTH, GAP, LETTER)
    body, legend = fc.split_right_band(image(scatter))          # the scatter legend goes above the null
    right = ([('', legend)] if legend is not None else []) + [('G', image(null))]
    save(fc.vstack([top, fc.compose_columns([[('F', body)], right], WIDTH, GAP, LETTER)], 0), name)
