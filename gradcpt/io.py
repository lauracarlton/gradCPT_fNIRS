"""Pickle files with a JSON sidecar holding the settings they were made with."""
import datetime
import gzip
import json
import os
import pickle
from importlib.metadata import version

import cedalion  # noqa: F401  (registers the unit handling (.pint) the pickled arrays need)

from . import __version__


def load(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} - run the earlier stages first')
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def _sidecar(path):
    return path[:-len('.pkl.gz')] + '.json'


def _settings(cfg):
    d = cfg.to_dict()
    d.pop('paths'), d.pop('figures')             # do not change the results of the stages
    return json.loads(json.dumps(d))


def save(cfg, obj, path, **info):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}'
    with gzip.open(tmp, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    with open(_sidecar(path), 'w') as f:
        json.dump({'GeneratedBy': {'gradcpt': __version__, 'cedalion': version('cedalion')},
                   'Date': datetime.datetime.now().isoformat(timespec='seconds'), **info,
                   'Settings': _settings(cfg)}, f, indent=1)


def done(cfg, path, overwrite=False, sections=None):
    """
    True if `path` exists and was made with the current settings; an existing file made with others is an error.
    sections: compare only these settings sections (the ones the file depends on); None = all.
    """
    if overwrite or not os.path.exists(path):
        return False
    with open(_sidecar(path)) as f:
        old, new = json.load(f)['Settings'], _settings(cfg)
        if sections is not None:
            old, new = ({k: d.get(k) for k in sections} for d in (old, new))
        if old != new:
            raise RuntimeError(f'{path} was made with other settings: use --overwrite or another output_dir')
    print('exists:', path)
    return True
