"""Frozen sequence allocation and provenance checks shared by render and training."""

import hashlib
import json

import numpy as np

from ntd.pilot_data import ROOT, digest, frame_path, seed as pilot_seed

MANIFEST_PATH = ROOT / 'configs/dataset_manifest.json'
MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
MANIFEST_SHA = digest(MANIFEST_PATH)
ARTIFACTS = ROOT / 'artifacts'
DATASET = ARTIFACTS / 'dataset'
PILOT = ROOT / 'pilot'
SPP = tuple(MANIFEST['noisy_spp'])
REF = MANIFEST['reference_spp']
FRAMES = range(1, MANIFEST['frames_per_sequence'] + 1)
CONDITIONS = ('object-camera', 'camera', 'lighting', 'stationary', 'mixed')
PILOT_CONDITIONS = {'studio_01': 'object-camera', 'mechanism_01': 'object-lighting', 'interior_01': 'stationary'}
SEQUENCES = {
    name: {
        'id': name, 'family': family['id'], 'split': family['split'], 'variant': index,
        'scene_seed': family['seed'] * 10 + index,
        'condition': PILOT_CONDITIONS.get(name, CONDITIONS[index - 1]),
        'pilot': name in MANIFEST['pilot_sources'],
    }
    for family in MANIFEST['families'] for index, name in enumerate(family['sequences'], 1)
}


def seed(spec, frame, spp):
    if spec['pilot'] and spp <= 256:
        return pilot_seed(spec['id'], frame, spp)
    token = f"{MANIFEST['dataset']}/{spec['scene_seed']}/{spec['id']}/{frame}/{spp}".encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:4], 'little') & 0x7fffffff


def levels(spec, frame):
    extra = (128, 512) if frame in MANIFEST['convergence'].get(spec['id'], ()) else ()
    return (*SPP, REF, *extra)


def metadata(root, spec, frame, verify=True):
    path = frame_path(root, spec['id'], frame)
    info = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if (info['manifest_sha256'] != MANIFEST_SHA or info['sequence_id'] != spec['id']
            or info['frame_id'] != frame or info['family'] != spec['family'] or info['split'] != spec['split']
            or (verify and info['sha256'] != digest(path))):
        raise ValueError(f'Invalid frame bundle {spec["id"]}/{frame}')
    return info


def frame_arrays(root, spec, frame, verify=False):
    info = metadata(root, spec, frame, verify)
    with np.load(frame_path(root, spec['id'], frame), allow_pickle=False) as f:
        return dict(f), info


def specs(split):
    return [spec for spec in SEQUENCES.values() if split == 'all' or spec['split'] == split]
