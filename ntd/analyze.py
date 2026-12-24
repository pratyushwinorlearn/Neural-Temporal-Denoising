"""Materialize measured dataset provenance, paired comparisons, and report figures."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ntd.pilot_data import ROOT, atomic_json, frame_path
from ntd.pilot_evaluate import mae, spatial
from ntd.benchmark import BENCHMARKS
from ntd.corpus import ARTIFACTS, DATASET, FRAMES, MANIFEST, MANIFEST_SHA, REF, SEQUENCES, specs, frame_arrays, metadata
from ntd.model import ARM_NAMES
from ntd.showcase import LABELS
from ntd.previews import display


def coherent_motion(arrays):
    flow = arrays['backward_flow']
    moving = arrays['history_visible'] & (np.linalg.norm(flow, axis=-1) > .5)
    for axis in (0, 1):
        for step in (-1, 1):
            moving &= (arrays['object_id'] == np.roll(arrays['object_id'], step, axis))
            moving &= np.linalg.norm(flow - np.roll(flow, step, axis), axis=-1) < .10
    native = arrays['cycles_vector_4'][..., :2] * (1, -1)
    return np.linalg.norm(native[moving] - flow[moving], axis=-1)


def audit(root, out):
    index = json.loads((root / 'index-all.json').read_text(encoding='utf-8'))
    if index['manifest_sha256'] != MANIFEST_SHA or len(index['sequences']) != 40:
        raise ValueError('Expected the complete verified dataset index')
    convergence, motion, inventory, reuse, stability, parts = [], [], [], [], [], defaultdict(list)
    all_bytes, elapsed, masks = 0, 0., defaultdict(int)
    for seq in index['sequences']:
        spec = SEQUENCES[seq['sequence']]
        for frame in FRAMES:
            path = frame_path(root, spec['id'], frame)
            m = metadata(root, spec, frame, verify=False)
            i = frame - 1
            if m['sha256'] != seq['source_sha256'][i]:
                raise ValueError(f'Archive changed after verification {spec["id"]}/{frame}')
            all_bytes += path.stat().st_size + path.with_suffix('.json').stat().st_size
            elapsed += m['wall_seconds']
            parts[spec['family']].append(m['wall_seconds'])
            if m['pilot_sha256']:
                reuse.append((spec['id'], frame))
            integrity = seq['audit'][i]
            stability.append((integrity['minimum_object_agreement'], integrity['maximum_depth_p95']))
            for key in ('disoccluded', 'usable', 'invalid'):
                if key == 'disoccluded':
                    masks['geometric_rejection_in_view'] += integrity[key]
                    if spec['condition'] in ('lighting', 'stationary'):
                        masks['static_geometric_rejection'] += integrity[key]
                    else:
                        masks['disoccluded'] += integrity[key]
                else:
                    masks[key] += integrity[key]
            inventory.append({'sequence': spec['id'], 'frame': frame, 'sha256': m['sha256']})
            if '512' in m['renders'] or frame in (4, 12, 20):
                arrays, _ = frame_arrays(root, spec, frame, verify=True)
                if '512' in m['renders']:
                    refs = {s: display(arrays[f'rgb_{s}']) for s in (128, 256, 512)}
                    convergence.append({
                        'sequence': spec['id'], 'split': spec['split'], 'frame': frame,
                        'render_ms': {str(s): m['renders'][str(s)]['render_seconds_including_exr_write'] * 1000
                                      for s in refs},
                        **{f'{a}_vs_{b}': {**spatial(refs[a], refs[b]), 'display_mae': mae(refs[a] - refs[b])}
                           for a, b in ((128, 256), (256, 512), (128, 512))},
                    })
                if frame in (4, 12, 20):
                    motion.append(coherent_motion(arrays))
    measured = np.concatenate(motion)
    percentiles = np.quantile(measured, [.50, .95, .99]).tolist()
    if percentiles[1] > .15 or not all(masks[key] for key in ('disoccluded', 'usable', 'invalid')):
        raise ValueError(f'Motion or visibility checks failed: {percentiles}, {masks}')
    result = {
        'manifest_sha256': MANIFEST_SHA, 'frames': len(inventory), 'reused_pilot_frames': len(reuse),
        'unique_seeds': index['unique_seeds'], 'archive_bytes': all_bytes, 'render_and_pack_wall_seconds': elapsed,
        'mean_seconds_per_family': {family: statistics.mean(times) for family, times in parts.items()},
        'native_vs_analytic_motion_px': {'p50': percentiles[0], 'p95': percentiles[1], 'p99': percentiles[2],
                                         'coherent_pixel_count': len(measured), 'sampled_frames': [4, 12, 20]},
        'minimum_stable_object_agreement': min(x[0] for x in stability),
        'maximum_stable_depth_p95': max(x[1] for x in stability), 'mask_counts': masks,
        'convergence': convergence, 'frame_sha256': inventory,
    }
    atomic_json(out / 'dataset_audit.json', result)
    return result


def paired_uncertainty(summary, selected):
    measures = ('psnr_db', 'ssim', 'temporal_mae', 'warped_temporal_mae', 'disocclusion_mae')
    result = []
    rng = np.random.default_rng(802)
    entries = {(r['sequence'], r['spp'], r['method']): r for r in summary['by_sequence']}
    for spp in MANIFEST['noisy_spp']:
        for baseline in ('spatial', 'oidn'):
            for metric in measures:
                families = defaultdict(list)
                for (sequence, budget, name), row in entries.items():
                    if budget == spp and name == selected:
                        a, b = row[metric], entries[sequence, spp, baseline][metric]
                        if a is not None and b is not None:
                            families[row['family']].append(a - b)
                arrays = [np.asarray(values) for values in families.values()]
                draws = np.concatenate([a[rng.integers(len(a), size=(4000, len(a)))] for a in arrays], axis=1)
                result.append({
                    'spp': spp, 'baseline': baseline, 'metric': metric,
                    'selected_minus_baseline': float(np.concatenate(arrays).mean()),
                    'conditional_sequence_resample_interval': np.quantile(draws.mean(axis=1), [.025, .975]).tolist(),
                    'family_means': {key: statistics.mean(values) for key, values in families.items()},
                })
    return result


def figures(benchmarks, models, figures_dir, audit_info):
    figures_dir.mkdir(parents=True, exist_ok=True)
    lock = json.loads((benchmarks / 'locked_selection.json').read_text(encoding='utf-8'))
    summary = json.loads((benchmarks / 'test_summary.json').read_text(encoding='utf-8'))
    selected = lock['selected_temporal']
    atomic_json(benchmarks / 'paired_uncertainty.json', {
        'scope': 'Within-family sequence resampling, fixed two families. No seed or new-family uncertainty.',
        'pairs': paired_uncertainty(summary, selected),
    })
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .22})
    short = {'spatial': 'Spatial', 'recurrent': 'Recurrent', 'gated': 'Gated',
             'gated_no_temporal': 'Gate without temporal loss'}
    colors = {'raw': '#777775', 'oidn': '#b66535', 'spatial': '#4b728f', 'recurrent': '#915677',
              'gated': '#147364', 'gated_no_temporal': '#617647'}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    for arm in ARM_NAMES:
        path = models / arm / 'curve.jsonl'
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        val = [row for row in rows if row['validation']]
        axes[0].plot([r['step'] for r in rows], [r['recon'] for r in rows], label=short[arm], color=colors[arm])
        axes[1].plot([r['step'] for r in val], [r['validation']['psnr_db'] for r in val],
                     marker='o', markersize=3, color=colors[arm], label=short[arm])
    for ax in axes:
        ax.set_xlabel('Optimizer update')
    axes[0].set_ylabel('Training reconstruction MAE')
    axes[0].set_yscale('log')
    axes[1].set_ylabel('Validation PSNR at 2 spp (dB)')
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(figures_dir / 'learning_curves.png', dpi=160)
    plt.close(fig)

    methods = ('raw', 'oidn', 'spatial', 'recurrent', 'gated', 'gated_no_temporal', f"fixed_{lock['blend_alpha']:.2f}")
    fig, axs = plt.subplots(1, 2, figsize=(10.3, 4), layout='constrained')
    for name in methods:
        rows = sorted((r for r in summary['aggregate'] if r['method'] == name), key=lambda row: row['spp'])
        color = colors.get(name, '#9a824e')
        label = short.get(name, LABELS.get(name, 'Fixed blend'))
        axs[0].plot([r['total_ms'] for r in rows], [r['psnr_db'] for r in rows], '-o',
                    markersize=4, color=color, label=label)
        axs[1].plot([r['spp'] for r in rows], [r['warped_temporal_mae'] for r in rows], '-o',
                    markersize=4, color=color, label=label)
    axs[0].axvline(statistics.mean(r['reference_render_ms'] for r in summary['aggregate']), color='#999999',
                   linestyle=':', linewidth=1, label='256 spp render')
    axs[0].set_xscale('log')
    axs[0].set_xlabel('Render + reconstruction (ms/frame)')
    axs[0].set_ylabel('Held-out PSNR (dB)')
    axs[1].set_xticks(MANIFEST['noisy_spp'])
    axs[1].set_xlabel('Samples per pixel')
    axs[1].set_ylabel('Warped temporal residual MAE')
    axs[1].set_yscale('log')
    axs[0].legend(frameon=False, fontsize=7)
    fig.savefig(figures_dir / 'quality_speed.png', dpi=170)
    plt.close(fig)

    check = audit_info['convergence']
    y = np.arange(len(check))
    fig, ax = plt.subplots(figsize=(8.4, 4), layout='constrained')
    for key, color, marker in (('128_vs_256', '#a85e3a', 's'), ('256_vs_512', '#147364', 'o')):
        ax.scatter([r[key]['psnr_db'] for r in check], y, color=color, marker=marker,
                   label=key.replace('_vs_', ' vs '))
    ax.set_yticks(y, [f"{r['sequence']} / {r['frame']:02d}" for r in check])
    ax.invert_yaxis()
    ax.set_xlabel('PSNR between independently seeded reference renders (dB)')
    ax.legend(frameon=False)
    fig.savefig(figures_dir / 'reference_convergence.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--models', type=Path, default=ARTIFACTS / 'models')
    parser.add_argument('--benchmarks', type=Path, default=BENCHMARKS)
    parser.add_argument('--figures', type=Path, default=ROOT / 'docs/figures')
    args = parser.parse_args()
    if not (args.benchmarks / 'test_summary.json').exists():
        parser.error('Complete locked test evaluation first')
    dataset_audit = audit(args.dataset, args.benchmarks)
    figures(args.benchmarks, args.models, args.figures, dataset_audit)


if __name__ == '__main__':
    main()
