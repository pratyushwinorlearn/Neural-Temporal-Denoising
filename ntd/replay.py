"""Replay an existing held-out prediction and check it against the fixed benchmark."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ntd.pilot_data import atomic_json, digest
from ntd.pilot_evaluate import spatial
from ntd.benchmark import BENCHMARKS, begin_models, inference
from ntd.corpus import ARTIFACTS, DATASET, FRAMES, MANIFEST, REF, SEQUENCES, SPP, frame_arrays
from ntd.packing import read_pack
from ntd.train import extract, gpu, setup_cuda
from ntd.previews import display


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', default=MANIFEST['showcase'][0], choices=MANIFEST['showcase'])
    parser.add_argument('--spp', type=int, default=2, choices=SPP)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--models', type=Path, default=ARTIFACTS / 'models')
    parser.add_argument('--benchmarks', type=Path, default=BENCHMARKS)
    parser.add_argument('--output', type=Path, help='Write the replay record outside the benchmark directory')
    args = parser.parse_args()
    locked = json.loads((args.benchmarks / 'locked_selection.json').read_text(encoding='utf-8'))
    if digest(args.dataset / 'index-all.json') != locked['verified_dataset_index_sha256']:
        raise ValueError('Replay requires the verified dataset used by the frozen benchmark')
    arm = locked['selected_temporal']
    setup_cuda()
    models, provenance = begin_models(args.models, dataset_sha=locked['verified_dataset_index_sha256'])
    if provenance[arm]['sha256'] != locked['provenance'][arm]['sha256']:
        raise ValueError('Selected weight fingerprint differs from the frozen benchmark')
    spec = SEQUENCES[args.sequence]
    inputs, _, grid, safe = gpu([extract(read_pack(args.dataset, spec), args.spp)])
    a, times, gate, peak = inference(models[arm], inputs, grid, safe)
    b, _, _, _ = inference(models[arm], inputs, grid, safe)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    with (args.benchmarks / 'test_frames.csv').open(encoding='utf-8', newline='') as stream:
        expected = {int(r['frame']): float(r['psnr_db']) for r in csv.DictReader(stream)
                    if r['sequence'] == args.sequence and int(r['spp']) == args.spp and r['method'] == arm}
    error = max(abs(spatial(a[t-1], display(frame_arrays(args.dataset, spec, t, verify=True)[0][f'rgb_{REF}']))['psnr_db']
                    - expected[t]) for t in FRAMES)
    if error > .12:
        raise AssertionError(f'Maximum frame PSNR replay error is {error:.4f} dB')
    output = args.output or args.benchmarks / 'replay.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, {
        'sequence': args.sequence, 'spp': args.spp, 'model': arm, 'frames': len(a),
        'repeat_max_abs_display_rgb': float(np.max(abs(a - b))), 'max_abs_psnr_difference_db': error,
        'mean_replay_inference_ms': float(np.mean(times) * 1000), 'peak_incremental_mib': peak,
        'max_gate': float(gate.max()), 'passed': True,
    })
    print(f'Replayed {args.sequence} at {args.spp} spp; maximum frame PSNR difference {error:.4f} dB')


if __name__ == '__main__':
    main()
