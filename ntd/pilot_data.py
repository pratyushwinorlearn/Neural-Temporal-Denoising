"""Dataset schema, verified frame reader, and a NumPy/PyTorch-compatible loader."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ntd.render_compat import accepts

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / 'configs/pilot_manifest.json'
MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
SPP = (1, 2, 4)
FEATURES = ('depth', 'normal', 'albedo', 'valid', 'backward_flow', 'history_in_bounds', 'history_visible')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pending.replace(path)


def seed(sequence_id, frame, spp):
    key = f"{MANIFEST['dataset']}/{sequence_id}/{frame}/{spp}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'little') & 0x7fffffff


def frame_path(output, sequence_id, frame):
    return Path(output) / 'frames' / sequence_id / f'{frame:04d}.npz'


def checked_metadata(path, sequence_id, frame, run_id=None):
    meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if (meta['sequence_id'] != sequence_id or meta['frame_id'] != frame
            or meta['manifest_sha256'] != digest(MANIFEST_PATH)
            or (run_id is not None and not accepts(meta['run_id'], run_id, 'pilot'))
            or meta['sha256'] != digest(path)):
        raise ValueError(f'Frame verification failed: {path}')
    return meta


def read_frame(output, sequence_id, frame):
    path = frame_path(output, sequence_id, frame)
    meta = checked_metadata(path, sequence_id, frame)
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays), meta


class PilotDataset:
    def __init__(self, output, split, spp, window=1):
        sequences = [s for s in MANIFEST['sequences'] if s['split'] == split]
        first, last = MANIFEST['frames']
        if not sequences or spp not in SPP or not 1 <= window <= last - first + 1:
            raise ValueError('Expected a manifest split, spp in {1, 2, 4}, and a valid causal window')
        self.output, self.spp, self.window = Path(output), spp, window
        self.items = [(s['id'], t) for s in sequences for t in range(first + window - 1, last + 1)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, item):
        sequence_id, end = self.items[item]
        frames = range(end - self.window + 1, end + 1)
        arrays = [read_frame(self.output, sequence_id, frame)[0] for frame in frames]
        inputs = {key: np.stack([a[key] for a in arrays]) for key in FEATURES}
        inputs['rgb'] = np.stack([a[f'rgb_{self.spp}'] for a in arrays])
        # The recurrent state starts empty at the first frame of every window.
        for key in ('backward_flow', 'history_visible', 'history_in_bounds'):
            inputs[key][0] = 0
        return {
            'sequence_id': sequence_id, 'frame_ids': np.asarray(frames, dtype=np.int64),
            'inputs': inputs, 'target': np.stack([a['rgb_128'] for a in arrays]),
        }
