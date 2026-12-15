"""
Network and parcel naming (Schaefer 17 networks), network colours and condition titles.

fNIRS (Adot / Schaefer) names are canonical: 'SomMotA', 'DefaultB', ... Parcels are named
'<network>_<area>_<n>_<hemisphere>' (e.g. 'ContA_PFC_2_LH'). fMRI results use their own network names
(FMRI_TO_NIRS_NETWORK maps them).
"""
import numpy as np

import cedalion.data


FMRI_TO_NIRS_NETWORK = {
    'VisCent': 'VisCent', 'VisPeri': 'VisPeri',
    'SomMot1': 'SomMotA', 'SomMot2': 'SomMotB',
    'DAN1': 'DorsAttnA', 'DAN2': 'DorsAttnB',
    'VAN1': 'SalVentAttnA', 'VAN2': 'SalVentAttnB',
    'LimbicB': 'LimbicB', 'LimbicA': 'LimbicA',
    'LimbicOFC': 'LimbicB', 'LimbicTempPole': 'LimbicA',
    'Exec1': 'ContA', 'Exec2': 'ContB', 'Exec3': 'ContC',
    'DMN1': 'DefaultA', 'DMN2': 'DefaultB', 'DMN3': 'DefaultC',
    'TempPar': 'TempPar',
}


NETWORK_TITLES = {
    'VisCent': 'Visual Central', 'VisPeri': 'Visual Peripheral',
    'SomMotA': 'Somatomotor A', 'SomMotB': 'Somatomotor B',
    'DorsAttnA': 'Dorsal Attention A', 'DorsAttnB': 'Dorsal Attention B',
    'SalVentAttnA': 'Ventral Attention A', 'SalVentAttnB': 'Ventral Attention B',
    'LimbicB': 'Limbic B', 'LimbicA': 'Limbic A',
    'ContA': 'Control A', 'ContB': 'Control B', 'ContC': 'Control C',
    'DefaultA': 'Default Mode A', 'DefaultB': 'Default Mode B', 'DefaultC': 'Default Mode C',
    'TempPar': 'Temporal Parietal',
}


NETWORKS = list(NETWORK_TITLES)


MEDIAL_WALL_PARCELS = ['Background+FreeSurfer_Defined_Medial_Wall',
                       'Background+FreeSurfer_Defined_Medial_Wall_LH',
                       'Background+FreeSurfer_Defined_Medial_Wall_RH']


TRIAL_TYPE_TITLES = {
    'mnt-correct': 'Correct Omissions', 'mnt-incorrect': 'Commission Errors',
    'city-incorrect': 'Omission Errors',
    'mnt-correct-in': 'In the Zone', 'mnt-correct-out': 'Out of the Zone',
}


def to_nirs_network(name):
    """Map an fMRI network name to its fNIRS name; fNIRS names pass through."""
    return FMRI_TO_NIRS_NETWORK.get(name, name)


def network_title(label):
    """Human-readable title for a network label, with or without _LH/_RH, in either naming."""
    return NETWORK_TITLES[to_nirs_network(base_network(label))]


def canonicalize_parcels(labels):
    """'Net1_SomMot1_3_LH' -> 'SomMot1_3_LH': drop Net* tokens, hemisphere last."""
    out = []
    for lbl in labels:
        parts = str(lbl).split('_')
        hemi = next((p for p in parts if p in ('LH', 'RH')), None)
        name = [p for p in parts if not p.startswith('Net') and p not in ('LH', 'RH')]
        out.append('_'.join(name + [hemi] if hemi else name))
    return out


def fmri_parcels_to_nirs(labels):
    """fMRI parcel names -> the fNIRS parcel naming used by Adot ('SomMot1_3_LH' -> 'SomMotA_3_LH')."""
    out = []
    for lbl in canonicalize_parcels(labels):
        parts = lbl.split('_')
        parts[0] = FMRI_TO_NIRS_NETWORK[parts[0]]
        out.append('_'.join(parts))
    return out


def network_label(parcel, split_hemi):
    """'ContA_PFC_2_LH' -> 'ContA' or (split_hemi) 'ContA_LH'."""
    tokens = str(parcel).split('_')
    if not split_hemi:
        return tokens[0]
    hemi = next((t for t in tokens[1:] if t in ('LH', 'RH')), None)
    return tokens[0] if hemi is None else f'{tokens[0]}_{hemi}'


def base_network(label):
    """'ContA_LH' -> 'ContA'."""
    label = str(label)
    for suffix in ('_LH', '_RH'):
        if label.endswith(suffix):
            return label[:-len(suffix)]
    return label


def network_labels(parcels, split_hemi):
    return [network_label(p, split_hemi) for p in parcels]


def network_colors():
    """Mean Schaefer parcel colour per network (fNIRS names), RGB in 0-1."""
    parcel_colors = cedalion.data.get_icbm152_headmodel_files().load_parcel_colors()
    by_net = {}
    for parcel_name, rgb in parcel_colors.items():
        by_net.setdefault(parcel_name.split('_')[0], []).append(rgb)
    return {net: np.mean(rgbs, axis=0) / 255 for net, rgbs in by_net.items()}


def net_color(label, colors, lighten_rh=False):
    """Colour of a network label; optionally blend _RH toward white."""
    c = np.array(colors[to_nirs_network(base_network(label))], dtype=float)
    if lighten_rh and str(label).endswith('_RH'):
        c[:3] = 0.55 * c[:3] + 0.45
    return tuple(c)
