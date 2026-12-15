"""Stage 6, fMRI: event GLM (memory hungry: up to 140 GB for a subject with many runs).

    python scripts/06_fmri_event_glm.py --subject sub-XXX     (repeatable)      or   --all
"""
import _stage

from gradcpt.fmri import glm_subject as process
from gradcpt.fmri import fmri_subjects as subjects

_stage.run(process, subjects)
