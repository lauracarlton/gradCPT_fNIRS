"""Stage 5: VTC analysis, fNIRS.

    python scripts/05_fnirs_vtc.py --subject sub-XXX     (repeatable)      or   --all
"""
import _stage

from gradcpt.vtc import fnirs_subject as process
from gradcpt.subjects import fnirs_subjects as subjects

_stage.run(process, subjects)
