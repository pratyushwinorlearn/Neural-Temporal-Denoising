"""Freeze and evaluate the matched second-seed comparison."""

import argparse
import json
from pathlib import Path

from ntd.benchmark import BENCHMARKS, begin_models, suite, write
from ntd.corpus import ARTIFACTS, DATASET
from ntd.pilot_data import ROOT, atomic_json, digest
from ntd.train import setup_cuda


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'test'))
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--models', type=Path, default=ARTIFACTS / 'models-replication')
    parser.add_argument('--benchmarks', type=Path, default=BENCHMARKS)
    args = parser.parse_args()
    primary_path = args.benchmarks / 'locked_selection.json'
    primary = json.loads(primary_path.read_text(encoding='utf-8'))
    config = json.loads((ROOT / 'configs/replication.json').read_text(encoding='utf-8'))
    dataset_index = digest(args.dataset / 'index-all.json')
    if dataset_index != primary['verified_dataset_index_sha256']:
        raise ValueError('Replication needs the same verified corpus')
    arms = ('spatial', primary['selected_temporal'])
    setup_cuda()
    models, provenance = begin_models(args.models, arms, dataset_index)
    for arm, record in provenance.items():
        secondary = record['training']
        baseline = primary['provenance'][arm]['training']['identity']['experiment']
        if (secondary['identity']['experiment'] != {**baseline, 'seed': config['seed']}
                or secondary['updates'] != config['updates']):
            raise ValueError(f'Replication training configuration differs for {arm}')
    lock_path = args.benchmarks / 'replication_lock.json'
    result = {'primary_lock_sha256': digest(primary_path), 'dataset_index_sha256': dataset_index,
              'seed': config['seed'], 'provenance': provenance}
    if args.mode == 'freeze':
        if lock_path.exists():
            raise FileExistsError('Replication is already frozen')
        atomic_json(lock_path, result)
        print('FROZEN REPLICATION', *arms, flush=True)
    else:
        if json.loads(lock_path.read_text(encoding='utf-8')) != result:
            raise ValueError('Replication provenance changed after freezing')
        rows = suite(args.dataset, models, 'test', [], classics=False)
        write(args.benchmarks, 'replication', rows)


if __name__ == '__main__':
    main()
