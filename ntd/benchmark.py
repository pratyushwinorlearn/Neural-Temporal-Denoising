"""Validation-only selection and the locked held-out benchmark."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ntd.pilot_data import ROOT, atomic_json, digest
from ntd.pilot_evaluate import history_grid, mae, spatial, warp as warp_numpy
from ntd.corpus import ARTIFACTS, DATASET, FRAMES, MANIFEST, MANIFEST_SHA, REF, SPP, frame_arrays, specs
from ntd.model import ARM_NAMES, CONFIG, Denoiser, step, warp
from ntd.packing import read_pack, tone
from ntd.train import extract, gpu, setup_cuda
from ntd.previews import display

BENCHMARKS = ROOT / 'benchmarks'
SHOWCASE = ARTIFACTS / 'showcase-frames'


def srgb(a):
    return np.where(a <= .0031308, 12.92 * a, 1.055 * np.maximum(a, 0) ** (1 / 2.4) - .055)


def begin_models(root, arms=ARM_NAMES, dataset_sha=None):
    if dataset_sha is not None:
        lock = json.loads((root / 'dataset_lock.json').read_text(encoding='utf-8'))
        if lock != {'index_sha256': dataset_sha, 'manifest_sha256': MANIFEST_SHA}:
            raise ValueError('Checkpoint training corpus differs from the verified evaluation corpus')
    models, provenance = {}, {}
    for arm in arms:
        path = root / arm / 'best.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        identity = checkpoint['identity']
        if identity['manifest_sha256'] != MANIFEST_SHA or identity['split'] != 'train' or identity['arm'] != arm:
            raise ValueError(f'Checkpoint provenance mismatch for {arm}')
        summary = json.loads((path.parent / 'summary.json').read_text(encoding='utf-8'))
        if summary['identity'] != identity or summary['checkpoint'] != checkpoint['validation']:
            raise ValueError(f'Checkpoint summary mismatch for {arm}')
        model = Denoiser(arm, identity['experiment']['widths'], identity['experiment']['hidden_channels'])
        model.load_state_dict(checkpoint['model'])
        models[arm] = model.cuda().to(memory_format=torch.channels_last).eval()
        provenance[arm] = {'sha256': digest(path), 'checkpoint_validation': checkpoint['validation'],
                           'training': summary}
    return models, provenance


@torch.inference_mode()
def inference(model, inputs, grids, safe, disable=False):
    # Warm both the reset and recurrent path. Timed samples include per-frame synchronization.
    state = None
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for t in range(3):
            _, state, _ = step(model, inputs[:, t], grids[:, t], safe[:, t], state, disable)
        del state
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        state, predictions, gates, times = None, [], [], []
        for t in range(inputs.shape[1]):
            start = perf_counter()
            prediction, state, gate = step(model, inputs[:, t], grids[:, t], safe[:, t], state, disable)
            torch.cuda.synchronize()
            times.append(perf_counter() - start)
            predictions.append(prediction[0])
            gates.append(gate[0, 0])
        peak = torch.cuda.max_memory_allocated() - base
    rgb = torch.stack(predictions).permute(0, 2, 3, 1).float().cpu().numpy()
    return srgb(rgb), times, torch.stack(gates).cpu().numpy(), peak / 2**20


@torch.inference_mode()
def fixed_blend(oidn, grid, safe, alpha):
    color = torch.from_numpy(tone(oidn)).permute(0, 3, 1, 2).cuda()
    outputs, times = [], []
    prior = None
    torch.cuda.synchronize()
    for t, current in enumerate(color):
        start = perf_counter()
        if prior is not None:
            current = torch.lerp(current, warp(prior[None], grid[:, t])[0], alpha * safe[0, t])
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
        outputs.append(current)
        prior = current
    return srgb(torch.stack(outputs).permute(0, 2, 3, 1).cpu().numpy()), times


def records(spec, budget, method, prediction, ref, previous_grids, disocclusion, reference512, render_timing,
            inference_timing, oidn_timing, reference_timing, peak, gate=None):
    rows = []
    for i, (pred, truth) in enumerate(zip(prediction, ref)):
        residual = pred - truth
        temporal = warped = rejected = disoccluded = psnr512 = ssim512 = retention = None
        if i:
            temporal = mae(residual - (prediction[i - 1] - ref[i - 1]))
            grid, safe = previous_grids[i - 1]
            warped = mae(residual - warp_numpy(prediction[i - 1] - ref[i - 1], grid), safe)
            rejected = mae(residual, disocclusion[i])
            if spec['condition'] not in ('lighting', 'stationary'):
                disoccluded = rejected
            if gate is not None:
                retention = mae(gate[i], safe)
                if gate[i][~safe].any():
                    raise ValueError(f'Gate retained invalid history for {spec["id"]}/{i + 1}')
        if i in reference512:
            check = spatial(pred, reference512[i])
            psnr512, ssim512 = check['psnr_db'], check['ssim']
        rows.append({
            'sequence': spec['id'], 'family': spec['family'], 'condition': spec['condition'],
            'split': spec['split'], 'frame': i + 1, 'spp': budget, 'method': method,
            **spatial(pred, truth), 'temporal_mae': temporal, 'warped_temporal_mae': warped,
            'disocclusion_mae': disoccluded, 'geometric_rejection_mae': rejected,
            'psnr_512_db': psnr512, 'ssim_512': ssim512,
            'gate_mean_on_valid_history': retention,
            'render_ms': render_timing[i] * 1000, 'inference_ms': inference_timing[i] * 1000,
            'oidn_ms': oidn_timing[i] * 1000,
            'total_ms': (render_timing[i] + inference_timing[i] + oidn_timing[i]) * 1000,
            'reference_render_ms': reference_timing[i] * 1000, 'inference_peak_incremental_mib': peak,
        })
    return rows


def suite(dataset, models, split, blends, locked=None, classics=True):
    rows = []
    for spec in specs(split):
        frames, metadata = zip(*(frame_arrays(dataset, spec, t, verify=True) for t in FRAMES))
        pack = read_pack(dataset, spec)
        ref = np.stack([display(a[f'rgb_{REF}']) for a in frames])
        ref512 = {i: display(a['rgb_512']) for i, a in enumerate(frames) if 'rgb_512' in a}
        ref_ms = [info['renders'][str(REF)]['render_seconds_including_exr_write'] for info in metadata]
        history = [history_grid(a, p) for a, p in zip(frames[1:], frames[:-1])]
        disocclusion = np.stack([a['history_in_bounds'] & ~a['history_visible'] for a in frames])
        export = {'reference': ref, 'disocclusion': disocclusion} if locked and spec['id'] in MANIFEST['showcase'] else None
        for budget in SPP:
            inputs, _, grid, safe = gpu([extract(pack, budget)])
            render_times = [info['renders'][str(budget)]['render_seconds_including_exr_write'] for info in metadata]
            oidn_times = [info['renders'][str(budget)]['oidn_seconds'] for info in metadata]
            zero = [0.] * len(frames)

            def accumulate(method, rgb, inference_times, oidn_cost=zero, peak=0., gate=None):
                rows.extend(records(spec, budget, method, rgb, ref, history, disocclusion, ref512,
                                    render_times, inference_times, oidn_cost, ref_ms, peak, gate))
                if export is not None and method in ('raw', 'oidn', 'spatial', locked['selected_temporal']):
                    export[f'{method}_{budget}'] = rgb

            if classics:
                raw = np.stack([a[f'rgb_{budget}'] for a in frames])
                oidn = np.stack([a[f'oidn_{budget}'] for a in frames])
                accumulate('raw', display(raw), zero)
                accumulate('oidn', display(oidn), zero, oidn_times)
                for alpha in blends:
                    rgb, times = fixed_blend(oidn, grid, safe, alpha)
                    accumulate(f'fixed_{alpha:.2f}', rgb, times, oidn_times)
            for name, model in models.items():
                rgb, times, gate, peak = inference(model, inputs, grid, safe)
                accumulate(name, rgb, times, peak=peak, gate=gate if model.gated else None)
                if export is not None and name == locked['gate_model']:
                    export[f'gate_{budget}'] = gate
                if locked and name == locked['selected_temporal']:
                    rgb, times, _, peak = inference(model, inputs, grid, safe, disable=True)
                    accumulate('selected_no_history', rgb, times, peak=peak)
        if export is not None:
            SHOWCASE.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(SHOWCASE / f'{spec["id"]}.npz', **export)
        print('BENCHMARKED', split, spec['id'], flush=True)
    return rows


SCORES = ('psnr_db', 'ssim', 'temporal_mae', 'warped_temporal_mae', 'disocclusion_mae', 'geometric_rejection_mae',
          'psnr_512_db', 'ssim_512', 'render_ms', 'inference_ms', 'oidn_ms', 'total_ms',
          'reference_render_ms', 'inference_peak_incremental_mib', 'gate_mean_on_valid_history')


def groups(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    result = []
    for values, entries in grouped.items():
        stats = {key: statistics.mean(field) if (field := [r[key] for r in entries if r[key] is not None])
                 else None for key in SCORES}
        result.append({**dict(zip(keys, values)), **stats, 'frames': len(entries),
                       'inference_p95_ms': float(np.quantile([r['inference_ms'] for r in entries], .95))})
    return result


def write(root, split, rows):
    root.mkdir(parents=True, exist_ok=True)
    with (root / f'{split}_frames.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output = {'by_sequence': groups(rows, ('sequence', 'family', 'condition', 'method', 'spp')),
              'by_family': groups(rows, ('family', 'method', 'spp')),
              'by_condition': groups(rows, ('condition', 'method', 'spp')),
              'aggregate': groups(rows, ('method', 'spp'))}
    atomic_json(root / f'{split}_summary.json', output)
    return output


def select(rows, provenance):
    aggregates = {r['method']: r for r in groups(rows, ('method',))}
    def score(r):
        return r['psnr_db'] - CONFIG['checkpoint_temporal_penalty_db'] * r['warped_temporal_mae']
    blend = max((r for r in aggregates.values() if r['method'].startswith('fixed_')), key=score)
    spatial = aggregates['spatial']
    temporal = [aggregates[key] for key in ARM_NAMES if key != 'spatial']
    feasible = [r for r in temporal
                if r['psnr_db'] >= spatial['psnr_db'] - CONFIG['selection_psnr_margin_db']
                and r['ssim'] >= spatial['ssim'] - CONFIG['selection_ssim_margin']]
    selected = min(feasible, key=lambda r: r['warped_temporal_mae']) if feasible else max(temporal, key=score)
    gate = selected['method'] if selected['method'].startswith('gated') else 'gated'
    return {'dataset_manifest_sha256': MANIFEST_SHA, 'selected_temporal': selected['method'],
            'gate_model': gate, 'blend_alpha': float(blend['method'][6:]), 'validation': aggregates,
            'validation_spatial_margins_met': bool(feasible), 'provenance': provenance,
            'checkpoint_score': 'PSNR - 40 × warped temporal MAE',
            'selection_rule': 'Lowest warped temporal MAE among validation models within both spatial margins; '
                              'otherwise highest checkpoint score. Fixed weight uses checkpoint score.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('validation', 'test'))
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--models', type=Path, default=ARTIFACTS / 'models')
    parser.add_argument('--out', type=Path, default=BENCHMARKS)
    args = parser.parse_args()
    lock_path = args.out / 'locked_selection.json'
    integrity = args.dataset / 'index-all.json'
    if not integrity.is_file():
        parser.error('Complete the full dataset integrity pack before benchmarking')
    if args.split == 'test' and not lock_path.is_file():
        parser.error('Freeze validation-only selection before evaluating test')
    if args.split == 'validation' and lock_path.exists():
        parser.error('Selection is already frozen. Use a new --out directory for an independent experiment.')
    setup_cuda()
    models, provenance = begin_models(args.models, dataset_sha=digest(integrity))
    if args.split == 'test':
        locked = json.loads(lock_path.read_text(encoding='utf-8'))
        if (locked['dataset_manifest_sha256'] != MANIFEST_SHA
                or any(locked['provenance'][name]['sha256'] != provenance[name]['sha256'] for name in models)
                or locked['verified_dataset_index_sha256'] != digest(integrity)):
            raise ValueError('Frozen selection no longer matches checkpoints or data')
        rows = suite(args.dataset, models, 'test', [locked['blend_alpha']], locked)
    else:
        rows = suite(args.dataset, models, 'validation', CONFIG['blend_weights'])
    write(args.out, args.split, rows)
    if args.split == 'validation':
        result = select(rows, provenance)
        result['verified_dataset_index_sha256'] = digest(integrity)
        atomic_json(lock_path, result)
        print('FROZEN', result['selected_temporal'], 'fixed alpha', result['blend_alpha'], flush=True)


if __name__ == '__main__':
    main()
