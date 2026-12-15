"""Command line shared by the per-subject stage scripts."""
import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')


def run(process, list_subjects):
    from gradcpt.config import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument('--subject', action='append')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--list', action='store_true', help='print the analysed subjects')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    cfg = load_config()
    if a.list:
        print('\n'.join(list_subjects(cfg)))
        return
    if not (a.subject or a.all):
        ap.error('give --subject or --all')
    unknown = set(a.subject or []) - set(list_subjects(cfg))
    if unknown:
        ap.error(f'not an analysed subject: {sorted(unknown)}')
    for s in a.subject or list_subjects(cfg):
        process(cfg, s, overwrite=a.overwrite)
