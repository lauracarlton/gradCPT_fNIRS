"""Stage 1: raw .snirf -> optical density (both branches).

    python scripts/01_fnirs_preprocess.py --subject sub-XXX     (repeatable)      or   --all
"""
import _stage

from gradcpt.preprocessing import preprocess_subject as process
from gradcpt.subjects import fnirs_subjects as subjects

_stage.run(process, subjects)
