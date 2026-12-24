"""Verify frame archives and pack sequential, memory-mapped training crops."""

import argparse
import hashlib
import json
from pathlib import Path
from time import sleep

import numpy as np

from ntd.pilot_data import atomic_json, frame_path
from ntd.pilot_evaluate import history_grid
from ntd.corpus import DATASET, FRAMES, MANIFEST, MANIFEST_SHA, REF, SPP, frame_arrays, levels, metadata, seed, specs

PACK_VERSION = 1


def tone(rgb):
    x = np.maximum(rgb, 0)
    return x / (1 + x)


def read_pack(root, spec):
    folder = root / 'packed' / spec['id']
    index = json.loads((folder / 'index.json').read_text(encoding='utf-8'))
    if index['manifest_sha256'] != MANIFEST_SHA or index['version'] != PACK_VERSION:
        raise ValueError(f'Old pack {spec["id"]}')
    return (np.load(folder / 'pixels.npy', mmap_mode='r'),
            np.load(folder / 'flow.npy', mmap_mode='r'),
            np.load(folder / 'history.npy', mmap_mode='r'))


def pack(root, spec):
    folder = root / 'packed' / spec['id']
    sources = [metadata(root, spec, frame)['sha256'] for frame in FRAMES]
    index_path = folder / 'index.json'
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding='utf-8'))
        if (index['manifest_sha256'] == MANIFEST_SHA and index['version'] == PACK_VERSION
                and index['source_sha256'] == sources
                and all(file_digest(folder / name) == digest for name, digest in index['pack_sha256'].items())):
            return index
        index_path.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    width, height = MANIFEST['resolution']
    shape = (len(FRAMES), height, width)
    pixels = np.lib.format.open_memmap(folder / 'pixels.npy', 'w+', np.float16, (*shape, 20))
    flow = np.lib.format.open_memmap(folder / 'flow.npy', 'w+', np.float32, (*shape, 2))
    history = np.lib.format.open_memmap(folder / 'history.npy', 'w+', np.bool_, shape)
    previous, audits = None, []
    for i, frame in enumerate(FRAMES):
        a, m = frame_arrays(root, spec, frame)
        if any(not np.isfinite(value).all() for value in a.values()):
            raise ValueError(f'Non-finite bundle {spec["id"]}/{frame}')
        if any(m['renders'][str(s)]['frame_id'] != frame
               or m['renders'][str(s)]['seed'] != seed(spec, frame, s) for s in levels(spec, frame)):
            raise ValueError(f'Render ID or seed mismatch {spec["id"]}/{frame}')
        if np.any(a['history_visible'] & ~a['history_in_bounds']) or np.any(a['history_in_bounds'] & ~a['valid']):
            raise ValueError(f'Invalid history masks {spec["id"]}/{frame}')
        if not np.array_equal(a['valid'], a['object_id'] != 0) or np.any(a['depth'][~a['valid']]):
            raise ValueError(f'Invalid primary guides {spec["id"]}/{frame}')
        if (i == 0 or spec['condition'] == 'stationary') and np.any(a['backward_flow']):
            raise ValueError(f'Expected identity flow {spec["id"]}/{frame}')
        for j, spp in enumerate((*SPP, REF)):
            pixels[i, ..., 3*j:3*j+3] = tone(a[f'rgb_{spp}'])
        pixels[i, ..., 12:15] = a['normal']
        pixels[i, ..., 15:18] = a['albedo']
        pixels[i, ..., 18] = np.log1p(a['depth']) / 5
        pixels[i, ..., 19] = a['valid']
        flow[i] = a['backward_flow']
        history[i] = history_grid(a, previous)[1] if previous is not None else False
        previous = a
        audits.append({
            'frame': frame, 'seeds': [rec['seed'] for rec in m['renders'].values()],
            'minimum_object_agreement': min(rec['stable_object_agreement'] for rec in m['renders'].values()),
            'maximum_depth_p95': max(rec['stable_depth_abs_p95'] for rec in m['renders'].values()),
            'disoccluded': int((a['history_in_bounds'] & ~a['history_visible']).sum()),
            'usable': int(history[i].sum()), 'invalid': int((~a['valid']).sum()),
        })
    for field in (pixels, flow, history):
        field.flush()
    del pixels, flow, history, field
    result = {
        'version': PACK_VERSION, 'sequence': spec['id'], 'family': spec['family'], 'split': spec['split'],
        'manifest_sha256': MANIFEST_SHA, 'source_sha256': sources, 'audit': audits,
        'pack_sha256': {name: file_digest(folder / name) for name in ('pixels.npy', 'flow.npy', 'history.npy')},
    }
    atomic_json(index_path, result)
    return result


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--split', default='all', choices=('all', 'train', 'validation', 'test'))
    parser.add_argument('--sequence')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    pending = [s for s in specs(args.split) if not args.sequence or args.sequence == s['id']]
    if not pending:
        parser.error('No sequences match')
    indices = []
    while pending:
        done = []
        for spec in pending:
            complete = all(frame_path(args.dataset, spec['id'], t).with_suffix('.json').exists() for t in FRAMES)
            if not complete:
                if args.watch:
                    continue
                raise FileNotFoundError(f'Incomplete sequence {spec["id"]}')
            indices.append(pack(args.dataset, spec))
            done.append(spec)
            print('VERIFIED AND PACKED', spec['id'], flush=True)
        pending = [spec for spec in pending if spec not in done]
        if pending and not done:
            sleep(12)
    seeds = [value for pack_index in indices for frame in pack_index['audit'] for value in frame['seeds']]
    if len(set(seeds)) != len(seeds):
        raise ValueError('A render seed repeated across sampling roles')
    path = args.dataset / f'index-{args.sequence or args.split}.json'
    atomic_json(path, {'manifest_sha256': MANIFEST_SHA, 'unique_seeds': len(seeds), 'sequences': indices})


if __name__ == '__main__':
    main()
