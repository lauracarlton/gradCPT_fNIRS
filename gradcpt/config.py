"""All settings: the YAML files in config/ read into one read-only object (cfg.coverage.min_subjects, ...)."""
import copy
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ['paths', 'dataset', 'fnirs_common', 'evoked_response', 'vtc', 'figures']


class Config:
    """Read-only attribute view of a nested dict."""

    def __init__(self, d):
        object.__setattr__(self, '_d', d)

    def __getattr__(self, name):
        if name.startswith('__') or name not in self._d:
            raise AttributeError(f'no setting {name!r}')
        v = self._d[name]
        return Config(v) if isinstance(v, dict) else v

    def __setattr__(self, name, value):
        raise AttributeError('settings are read-only: edit the files in config/')

    def to_dict(self):
        return copy.deepcopy(self._d)


def load_config(config_dir=None):
    """Every file of config/ (or `config_dir` / $GRADCPT_CONFIG); paths_local.yaml overrides paths.yaml."""
    config_dir = config_dir or os.environ.get('GRADCPT_CONFIG') or os.path.join(REPO, 'config')
    d = {}
    for name in FILES:
        with open(os.path.join(config_dir, name + '.yaml')) as f:
            d.update(yaml.safe_load(f))
    local = os.path.join(config_dir, 'paths_local.yaml')
    if os.path.exists(local):
        with open(local) as f:
            d['paths'].update(yaml.safe_load(f)['paths'])
    root = d['paths']['fnirs_root']
    for k in ('adot_file', 'output_dir'):
        d['paths'][k] = os.path.join(root, d['paths'][k])       # an absolute path stays as it is
    return Config(d)
