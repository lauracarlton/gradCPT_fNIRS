"""
Run everything, in order, on one machine:  python run_all.py            (days; on a cluster use jobs/submit_all.sh)
Only the figures (group files exist):      python run_all.py --figures
"""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
STAGES = ['01_fnirs_preprocess', '02_fnirs_noise_model', '03_fnirs_image_recon', '04_fnirs_event_glm', '05_fnirs_vtc',
          '06_fmri_event_glm', '07_fmri_vtc']
GROUP_STEPS = ('02_fnirs_noise_model',)      # run once, not per subject
FIGURES = ['fig1', 'fig2', 'fig3', 'fig4', 'fig5', 'fig7', 'figS_hbo_hbr', 'figS_zone_timecourses']


def call(*args):
    print('>>', *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=REPO, check=True)


if '--figures' not in sys.argv:
    for s in STAGES:
        call(f'scripts/{s}.py', *([] if s in GROUP_STEPS else ['--all']))
    call('scripts/08_group.py')
for f in FIGURES:
    call(f'figures/{f}.py')
