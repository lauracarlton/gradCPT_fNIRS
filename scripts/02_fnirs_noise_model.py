"""Stage 2 (image_recon.noise.rule = group): floor and alpha_meas of the measurement variance from all subjects
(after every subject has finished stage 1). Nothing to do for the rules fixed and run."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
from gradcpt.config import load_config   # noqa: E402
from gradcpt.noise import compute_group  # noqa: E402

cfg = load_config()
if cfg.image_recon.noise.rule == 'group':
    compute_group(cfg)
else:
    print(f'image_recon.noise.rule = {cfg.image_recon.noise.rule}: no group noise model needed')
