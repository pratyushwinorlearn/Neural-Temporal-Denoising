"""Train the causal controls with resumable CUDA checkpoints."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ntd.pilot_data import atomic_json, digest
from ntd.corpus import ARTIFACTS, DATASET, MANIFEST_SHA, SPP, specs
from ntd.model import ARM_NAMES, CONFIG, Denoiser, display_torch, objective, rollout, sampling_grid, warp
from ntd.packing import read_pack


def extract(pack, budget, frames=slice(None), rows=slice(None), cols=slice(None)):
    pixels, flow, history = (a[frames, rows, cols] for a in pack)
    index = 3 * SPP.index(budget)
    control = np.full((*pixels.shape[:-1], 1), math.log2(budget) / 2, dtype=np.float16)
    inputs = np.concatenate((pixels[..., index:index + 3], pixels[..., 12:20], control), axis=-1)
    safe = history[..., None].copy()
    safe[0] = False
    return inputs, pixels[..., 9:12].copy(), flow.copy(), safe


def gpu(samples):
    tensors = [torch.from_numpy(np.stack(column)).permute(0, 1, 4, 2, 3).cuda()
               for column in zip(*samples)]
    current, target, flow, safe = tensors
    grid, valid = sampling_grid(flow, safe)
    return current.float(), target.float(), grid, valid


def sample_batch(packs, update):
    rng = np.random.default_rng(np.random.SeedSequence([CONFIG['seed'], update]))
    crop, window = CONFIG['crop'], CONFIG['window']
    samples = []
    for _ in range(CONFIG['batch']):
        pack = packs[int(rng.integers(len(packs)))]
        length, height, width, _ = pack[0].shape
        t = int(rng.integers(length - window + 1))
        y, x = int(rng.integers(height - crop + 1)), int(rng.integers(width - crop + 1))
        budget = int(rng.choice(SPP))
        samples.append(extract(pack, budget, slice(t, t + window), slice(y, y + crop), slice(x, x + crop)))
    return gpu(samples)


def checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.inference_mode()
def validate(model, validation):
    model.eval()
    scores, warped, spatial_mae = [], [], []
    for pack in validation:
        current, target, grid, valid = gpu([extract(pack, 2)])
        # Unroll the whole sequence. Microbatch the spatial control to bound activation memory.
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if model.recurrent:
                pred = rollout(model, current, grid, valid)
            else:
                pred = torch.cat([rollout(model, current[:, t:t + 4], grid[:, t:t + 4], valid[:, t:t + 4])
                                  for t in range(0, current.shape[1], 4)], dim=1)
        residual = display_torch(pred[0]) - display_torch(target[0])
        scores.append(float((-10 * residual.square().mean(dim=(1, 2, 3)).clamp_min(1e-10).log10()).mean()))
        previous = warp(residual[:-1], grid[0, 1:])
        mask = valid[0, 1:]
        warped.append(float(((residual[1:] - previous).abs() * mask).sum() / (3 * mask.sum().clamp_min(1))))
        spatial_mae.append(float(residual.abs().mean()))
    model.train()
    psnr, tw = float(np.mean(scores)), float(np.mean(warped))
    return {'psnr_db': psnr, 'warped_temporal_mae': tw, 'spatial_mae': float(np.mean(spatial_mae)),
            'selection_score': psnr - CONFIG['checkpoint_temporal_penalty_db'] * tw}


def setup_cuda():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Training needs a CUDA device with bfloat16 support')
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def train(arm, packs, validation, root, steps, smoke=False):
    folder = root / arm
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(CONFIG['seed'])
    model = Denoiser(arm).cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'],
                                  weight_decay=CONFIG['weight_decay'], fused=True)
    data_split = 'smoke' if smoke else 'train'
    identity = {'manifest_sha256': MANIFEST_SHA, 'experiment': CONFIG, 'arm': arm,
                'split': data_split, 'updates_requested': steps}
    checkpoint_path = folder / 'latest.pt'
    best_path = folder / 'best.pt'
    best_pending = folder / 'best.next.pt'
    best = {'selection_score': -math.inf}
    done, previous_seconds, peak_allocated, peak_reserved = 0, 0., 0, 0
    if checkpoint_path.is_file():
        state = torch.load(checkpoint_path, map_location='cuda', weights_only=True)
        if state['identity'] != identity:
            raise ValueError('Checkpoint was trained with a different configuration')
        done, best = state['step'], state['best']
        previous_seconds, peak_allocated, peak_reserved = state['seconds'], state['peak_allocated'], state['peak_reserved']
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
    if best_pending.exists():
        pending = torch.load(best_pending, map_location='cpu', weights_only=True)
        if pending['identity'] == identity and pending['validation'] == best:
            best_pending.replace(best_path)
        else:
            best_pending.unlink()
    if done >= steps and (folder / 'summary.json').is_file():
        print(f'{arm}: verified resume at step {done}', flush=True)
        return
    num_params = sum(p.numel() for p in model.parameters())
    weight = CONFIG['temporal_weight'] if arm in ('recurrent', 'gated') else 0.
    limit = CONFIG['max_seconds_per_arm']
    torch.cuda.reset_peak_memory_stats()
    start = last_time = perf_counter()
    last_step = done
    log_path = folder / 'curve.jsonl'
    recent = []
    if log_path.exists():
        recent = [row for line in log_path.read_text(encoding='utf-8').splitlines()
                  if (row := json.loads(line))['step'] <= done]
    with log_path.open('w', encoding='utf-8') as log:
        for row in recent:
            log.write(json.dumps(row) + '\n')
        interval = 10 if smoke else 100
        totals = torch.zeros(3, device='cuda')
        end = done if previous_seconds >= limit else steps
        for update in range(done + 1, end + 1):
            phase = (update - 1) / max(1, steps - 1)
            lr = CONFIG['learning_rate'] * min(1., update / (10 if smoke else 100)) * (.12 + .88 * (.5 + .5 * math.cos(math.pi * phase)))
            optimizer.param_groups[0]['lr'] = lr
            current, target, grid, valid = sample_batch(packs, update)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = rollout(model, current, grid, valid)
                loss, recon, temporal = objective(pred, target, grid, valid, weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1., foreach=True)
            optimizer.step()
            totals += torch.stack((loss.detach(), recon, temporal))
            due = update % CONFIG['validate_every'] == 0 or update == steps
            over_budget = perf_counter() - start + previous_seconds >= limit
            metrics = None
            if not smoke and (due or over_budget):
                metrics = validate(model, validation)
                if metrics['selection_score'] > best['selection_score']:
                    best = {'step': update, **metrics}
                    checkpoint(best_pending, {'model': model.state_dict(), 'identity': identity, 'validation': best})
            if update % interval == 0 or due or over_budget:
                averages = (totals / (update - last_step)).tolist()
                if not all(math.isfinite(x) for x in averages):
                    raise FloatingPointError(f'Non-finite {arm} loss at step {update}')
                now = perf_counter()
                row = {'step': update, 'loss': averages[0], 'recon': averages[1], 'temporal': averages[2],
                       'lr': lr, 'seconds': now - start + previous_seconds,
                       'updates_per_second': (update - last_step) / (now - last_time),
                       'allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                       'reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
                       'validation': metrics}
                log.write(json.dumps(row, allow_nan=False) + '\n')
                log.flush()
                print(arm, json.dumps(row, allow_nan=False), flush=True)
                last_time, last_step = now, update
                totals.zero_()
            if update % CONFIG['checkpoint_every'] == 0 or metrics is not None or due or over_budget:
                torch.cuda.synchronize()
                peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated())
                peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved())
                elapsed = perf_counter() - start + previous_seconds
                checkpoint(checkpoint_path, {'identity': identity, 'step': update, 'best': best,
                                             'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                                             'seconds': elapsed, 'peak_allocated': peak_allocated, 'peak_reserved': peak_reserved})
                if best_pending.exists():
                    best_pending.replace(best_path)
            done = update
            if over_budget:
                break
    total = previous_seconds + perf_counter() - start
    atomic_json(folder / 'summary.json', {
        'identity': identity, 'updates': done, 'checkpoint': best if not smoke else None,
        'parameters': num_params, 'wall_seconds': total, 'gpu_hour_upper_bound': total / 3600,
        'peak_allocated_mib': peak_allocated / 2**20, 'peak_reserved_mib': peak_reserved / 2**20,
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'amp': 'bfloat16',
        'budget_stopped': done < steps,
    })
    del optimizer, model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--out', type=Path, default=ARTIFACTS / 'models')
    parser.add_argument('--arm', default='all', choices=(*ARM_NAMES, 'all'))
    parser.add_argument('--steps', type=int, default=CONFIG['updates'])
    parser.add_argument('--seed', type=int, default=CONFIG['seed'])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.steps < 1 or args.seed < 0:
        parser.error('Training needs at least one update and a nonnegative seed')
    CONFIG['seed'] = args.seed
    training_index = (args.dataset / 'packed/studio_01/index.json' if args.smoke
                      else args.dataset / 'index-all.json')
    source = {'index_sha256': digest(training_index), 'manifest_sha256': MANIFEST_SHA}
    data_lock = args.out / 'dataset_lock.json'
    if data_lock.exists():
        if json.loads(data_lock.read_text(encoding='utf-8')) != source:
            raise ValueError('Training corpus changed. Use a new checkpoint directory.')
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        atomic_json(data_lock, source)
    setup_cuda()
    training = specs('train')[:1] if args.smoke else specs('train')
    packs = [read_pack(args.dataset, spec) for spec in training]
    validation = [] if args.smoke else [read_pack(args.dataset, spec) for spec in specs('validation')]
    for arm in ARM_NAMES if args.arm == 'all' else (args.arm,):
        train(arm, packs, validation, args.out, args.steps, args.smoke)


if __name__ == '__main__':
    main()
