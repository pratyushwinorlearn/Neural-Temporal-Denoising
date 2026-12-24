"""Verify saved training state and recompute the public benchmark claims."""

import csv
import json
import math
from collections import Counter, defaultdict
from itertools import product
from statistics import mean

import torch

from ntd.benchmark import BENCHMARKS
from ntd.corpus import ARTIFACTS, DATASET, FRAMES, MANIFEST, MANIFEST_SHA, SEQUENCES, SPP
from ntd.model import CONFIG
from ntd.pilot_data import ROOT, atomic_json, digest


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def training_runs(folder, provenance, seed, index_hash, logs):
    assert read(folder / 'dataset_lock.json') == {
        'manifest_sha256': MANIFEST_SHA, 'index_sha256': index_hash,
    }
    for arm, locked in provenance.items():
        run = folder / arm
        summary = read(run / 'summary.json')
        assert summary == locked['training'], arm
        updates = summary['updates']
        assert updates == CONFIG['updates'] == summary['identity']['updates_requested'] == 5000, arm
        assert not summary['budget_stopped']
        assert summary['identity'] == {
            'manifest_sha256': MANIFEST_SHA, 'split': 'train', 'arm': arm,
            'experiment': {**CONFIG, 'seed': seed}, 'updates_requested': updates,
        }
        curve_path = run / 'curve.jsonl'
        curve = [json.loads(line) for line in curve_path.read_text(encoding='utf-8').splitlines()]
        assert curve == [json.loads(line) for line in (logs / f'{arm}.jsonl').read_text(encoding='utf-8').splitlines()], arm
        assert [row['step'] for row in curve] == list(range(100, updates + 1, 100)), arm
        validation = [row for row in curve if row['validation'] is not None]
        assert [row['step'] for row in validation] == list(range(CONFIG['validate_every'], updates + 1, CONFIG['validate_every']))
        chosen = max(validation, key=lambda row: row['validation']['selection_score'])
        assert {'step': chosen['step'], **chosen['validation']} == summary['checkpoint'] == locked['checkpoint_validation']

        selected = run / 'best.pt'
        best_sha = digest(selected)
        assert best_sha == locked['sha256'], arm
        weights = torch.load(selected, map_location='cpu', weights_only=True)
        latest_path = run / 'latest.pt'
        final = torch.load(latest_path, map_location='cpu', weights_only=True)
        assert weights['identity'] == final['identity'] == summary['identity']
        assert weights['validation'] == final['best'] == summary['checkpoint']
        assert final['step'] == updates
        parameters = [parameter for group in final['optimizer']['param_groups'] for parameter in group['params']]
        states = final['optimizer']['state']
        assert len(parameters) == len(set(parameters)) == len(states) == len(final['model'])
        assert set(parameters) == set(states)
        assert {state['step'].item() for state in states.values()} == {updates}, arm
        assert sum(t.numel() for t in weights['model'].values()) == summary['parameters'] == 2501900
        yield {'arm': arm, 'seed': seed, 'optimizer_updates': updates,
               'optimizer_parameter_counters_checked': len(states), 'selected_step': chosen['step'],
               'selected_sha256': best_sha, 'latest_sha256': digest(latest_path),
               'training_log_sha256': digest(curve_path)}


def frame_scores(file_stem, split, methods):
    scores = defaultdict(list)
    keys = set()
    sequences = {name for name, spec in SEQUENCES.items() if spec['split'] == split}
    with (BENCHMARKS / f'{file_stem}_frames.csv').open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            name, spp, frame, method = row['sequence'], int(row['spp']), int(row['frame']), row['method']
            assert name in sequences and row['family'] == SEQUENCES[name]['family'] and row['split'] == split
            key = (name, spp, frame, method)
            assert key not in keys
            keys.add(key)
            for metric in ('psnr_db', 'warped_temporal_mae', 'total_ms'):
                value = row[metric]
                if metric == 'warped_temporal_mae':
                    assert bool(value) == (frame != FRAMES[0])
                if value:
                    scores[method, spp, metric].append(float(value))
    assert keys == set(product(sequences, SPP, FRAMES, methods)), file_stem
    averages = {key: mean(values) for key, values in scores.items()}
    for aggregate in read(BENCHMARKS / f'{file_stem}_summary.json')['aggregate']:
        for metric in ('psnr_db', 'warped_temporal_mae', 'total_ms'):
            assert math.isclose(averages[aggregate['method'], aggregate['spp'], metric],
                                aggregate[metric], rel_tol=1e-12, abs_tol=1e-12)
    return averages, len(keys)


def audit():
    primary_path = BENCHMARKS / 'locked_selection.json'
    primary = read(primary_path)
    replica = read(BENCHMARKS / 'replication_lock.json')
    index_path = DATASET / 'index-all.json'
    index = read(index_path)
    index_hash = digest(index_path)
    assert index_hash == primary['verified_dataset_index_sha256'] == replica['dataset_index_sha256']
    assert index['manifest_sha256'] == primary['dataset_manifest_sha256'] == MANIFEST_SHA
    assert digest(primary_path) == replica['primary_lock_sha256']
    assert len({family['id'] for family in MANIFEST['families']}) == len(MANIFEST['families']) == 8
    assert {row['sequence'] for row in index['sequences']} == set(SEQUENCES)
    splits = Counter(SEQUENCES[row['sequence']]['split'] for row in index['sequences'])
    assert splits == {'train': 25, 'validation': 5, 'test': 10}
    assert all(row['split'] == SEQUENCES[row['sequence']]['split']
               and row['family'] == SEQUENCES[row['sequence']]['family']
               and len(row['source_sha256']) == len(FRAMES) for row in index['sequences'])
    assert all(SEQUENCES[name]['split'] != 'test' for name in MANIFEST['pilot_sources'])
    test_families = sorted({spec['family'] for spec in SEQUENCES.values() if spec['split'] == 'test'})
    assert test_families == ['night_courtyard', 'outdoor_arcade']

    seed = CONFIG['seed']
    replica_seed = read(ROOT / 'configs/replication.json')['seed']
    selected = primary['selected_temporal']
    assert seed == 24017 and replica['seed'] == replica_seed == 48211 and selected == 'gated'
    assert set(primary['provenance']) == set(CONFIG['arms'])
    assert set(replica['provenance']) == {'spatial', selected}
    logs = BENCHMARKS / 'training'
    runs = list(training_runs(ARTIFACTS / 'models', primary['provenance'], seed, index_hash, logs))
    runs.extend(training_runs(ARTIFACTS / 'models-replication', replica['provenance'], replica_seed,
                             index_hash, logs / 'replication'))
    fixed = f"fixed_{primary['blend_alpha']:.2f}"
    main, main_rows = frame_scores('test', 'test',
                                  [*CONFIG['arms'], 'raw', 'oidn', fixed, 'selected_no_history'])
    second, second_rows = frame_scores('replication', 'test', ['spatial', selected])
    _, val_rows = frame_scores('validation', 'validation',
                               [*CONFIG['arms'], 'raw', 'oidn', *(f'fixed_{w:.2f}' for w in CONFIG['blend_weights'])])
    for spp in SPP:
        assert max((value, method) for (method, budget, metric), value in main.items()
                   if budget == spp and metric == 'psnr_db')[1] == fixed
    headline = []
    for run_seed, scores in ((seed, main), (replica_seed, second)):
        spatial = scores['spatial', 2, 'warped_temporal_mae']
        gated = scores[selected, 2, 'warped_temporal_mae']
        headline.append({'seed': run_seed, 'spp': 2, 'paired_frames': splits['test'] * (len(FRAMES) - 1),
                         'framewise_warped_mae': spatial, 'gated_warped_mae': gated,
                         'reduction_percent': 100 * (spatial - gated) / spatial})
    return {'dataset_manifest_sha256': MANIFEST_SHA, 'dataset_index_sha256': index_hash,
            'sequence_counts': splits, 'test_families': test_families,
            'checked_metric_rows': {'primary': main_rows, 'replication': second_rows, 'validation': val_rows},
            'runs': runs, 'headline': headline,
            'second_seed_4spp_psnr_delta_db': second[selected, 4, 'psnr_db'] - second['spatial', 4, 'psnr_db']}


if __name__ == '__main__':
    result = audit()
    atomic_json(BENCHMARKS / 'release_audit.json', result)
    for case in result['headline']:
        print(f"Seed {case['seed']}: {case['reduction_percent']:.4f}% lower warped temporal MAE")
    print(f"Verified {len(result['runs'])} training logs and optimizer checkpoints")
