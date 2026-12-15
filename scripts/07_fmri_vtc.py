"""Stage 7, fMRI: VTC analysis.

    python scripts/07_fmri_vtc.py --subject sub-XXX     (repeatable)      or   --all
"""
import _stage

from gradcpt.fmri import vtc_subject as process
from gradcpt.fmri import fmri_subjects as subjects

_stage.run(process, subjects)
