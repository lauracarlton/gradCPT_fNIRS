"""Stage 3: coverage and image reconstruction.

    python scripts/03_fnirs_image_recon.py --subject sub-XXX     (repeatable)      or   --all
"""
import _stage

from gradcpt.image_recon import reconstruct_subject as process
from gradcpt.subjects import fnirs_subjects as subjects

_stage.run(process, subjects)
