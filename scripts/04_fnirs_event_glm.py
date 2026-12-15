"""Stage 4: event GLM, fNIRS.

    python scripts/04_fnirs_event_glm.py --subject sub-XXX     (repeatable)      or   --all
"""
import _stage

from gradcpt.glm import fnirs_subject as process
from gradcpt.subjects import fnirs_subjects as subjects

_stage.run(process, subjects)
