"""Set-up shared by the figure scripts."""
import functools
import os
import sys
import warnings

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')

import matplotlib                     # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt       # noqa: E402

from gradcpt import figcompose as fc  # noqa: E402
from gradcpt import io, paths         # noqa: E402
from gradcpt.config import load_config            # noqa: E402
from gradcpt.headmodel import load_head_model     # noqa: E402

cfg = load_config()
F = cfg.figures
WIDTH, DPI, GAP, LETTER = F.width_px, F.dpi, round(0.015 * F.width_px), 0.022


def panel(func):
    """Run a panel function with matplotlib's default style, whatever was drawn before."""
    @functools.wraps(func)
    def wrapped(*a, **k):
        with plt.rc_context():
            plt.rcdefaults()
            out = func(*a, **k)
        plt.close('all')
        return out
    return wrapped


@functools.lru_cache(maxsize=None)
def head_model(trial_type=None, split=False):
    return load_head_model(cfg, trial_type=trial_type, split=split)


@functools.lru_cache(maxsize=None)
def group(modality, split):
    return io.load(paths.group_hrf(cfg, modality, split))


def image(path):
    return fc.trim(fc.load_rgb(path))


def save(canvas, name):
    out = os.path.join(paths.compiled(cfg), name)
    fc.save(canvas, out, DPI)
    print('saved', out + '.png', flush=True)
