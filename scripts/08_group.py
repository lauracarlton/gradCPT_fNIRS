"""Stage 8: group files (after every subject has finished stages 1-7)."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
from gradcpt.config import load_config   # noqa: E402
from gradcpt.group import compile_all    # noqa: E402

compile_all(load_config())
