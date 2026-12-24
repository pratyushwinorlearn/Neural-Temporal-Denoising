"""Windows entry point for the calibrated pilot and its validation."""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from ntd.pilot_data import MANIFEST, ROOT, atomic_json, checked_metadata, frame_path

BLENDER = Path('C:/Program Files/Blender Foundation/Blender 5.1/blender.exe')


def profile(output):
    samples = []
    for spec in MANIFEST['sequences']:
        for frame in spec['profile']:
            path = frame_path(output, spec['id'], frame)
            meta = checked_metadata(path, spec['id'], frame)
            samples.append({
                'sequence': spec['id'], 'frame': frame, 'seconds': meta['wall_seconds'],
                'bytes': path.stat().st_size + path.with_suffix('.json').stat().st_size,
                'has_256_spp': '256' in meta['renders'],
            })
    standard = [item for item in samples if not item['has_256_spp']]
    convergence = [item for item in samples if item['has_256_spp']]
    scale = json.loads((ROOT / 'configs/pilot_scale_manifest.json').read_text(encoding='utf-8'))
    frames = sum(len(f['sequences']) for f in scale['families']) * scale['frames_per_sequence']
    mean_s = statistics.mean(r['seconds'] for r in standard)
    mean_b = statistics.mean(r['bytes'] for r in standard)
    result = {
        'profile_frames': samples, 'count': len(samples),
        'profile_standard_mean_seconds': mean_s, 'profile_standard_mean_bytes': mean_b,
        'profile_all_mean_seconds': statistics.mean(item['seconds'] for item in samples),
        'profile_all_mean_bytes': statistics.mean(item['bytes'] for item in samples),
        'planned_frame_count': frames, 'standard_seconds_estimate': mean_s * frames,
        'standard_bytes_estimate': mean_b * frames,
        'conservative_seconds_estimate_using_slowest_profile_frame': max(r['seconds'] for r in samples) * frames,
        'conservative_bytes_estimate_using_largest_profile_frame': max(r['bytes'] for r in samples) * frames,
        'pilot_convergence_count': len(convergence),
        'scope': 'Frame bundles and sidecars at 256 square. Excludes previews, environment, and initialization. '
                 'Bounds apply only to the ten measured frames; unseen scene families can cost more.',
    }
    atomic_json(output / 'profile.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('calibrate', 'profile', 'pilot', 'frame', 'evaluate', 'verify'))
    parser.add_argument('--blender', type=Path, default=BLENDER)
    parser.add_argument('--output', type=Path, default=ROOT / 'pilot')
    parser.add_argument('--results', type=Path, default=ROOT / 'benchmarks/pilot')
    parser.add_argument('--repeat', type=Path, default=ROOT / 'pilot/repeat')
    parser.add_argument('--sequence')
    parser.add_argument('--frame', type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == 'verify':
        from ntd.pilot_verify import verify
        verify(output, args.repeat.resolve(), args.results.resolve())
        return
    if args.command == 'evaluate':
        from ntd.pilot_evaluate import evaluate
        evaluate(output, args.results.resolve())
        return
    if args.command == 'frame':
        start, end = MANIFEST['frames']
        if (args.sequence not in {s['id'] for s in MANIFEST['sequences']}
                or args.frame is None or not start <= args.frame <= end):
            parser.error('frame requires a pilot --sequence and --frame in 1–24')
    python = ROOT / '.venv/Scripts/python.exe'
    if Path(sys.executable).resolve() != python.resolve():
        parser.error(f'Launch with the project virtual environment: {python}')
    if not args.blender.is_file():
        parser.error('Blender 5.1 executable not found. Supply --blender.')
    output.mkdir(parents=True, exist_ok=True)
    cmd = [str(args.blender.resolve()), '-b', '--factory-startup', '-t', '6', '--python-exit-code', '1']
    if args.command == 'calibrate':
        cmd.append('--debug-cycles')
    cmd += ['--python', str(ROOT / 'ntd/cycles.py'), '--', args.command, str(output)]
    if args.command == 'frame':
        cmd += ['--sequence', args.sequence, '--frame', str(args.frame)]
    basename = args.command if args.command != 'frame' else f'frame-{args.sequence}-{args.frame:04d}'
    log = output / f'{basename}.log'
    print(f'Blender log: {log}', flush=True)
    start = perf_counter()
    with log.open('wb') as stream:
        exit_code = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT).returncode
    if exit_code:
        print('\n'.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-30:]), file=sys.stderr)
        sys.exit(exit_code)
    if args.command == 'profile':
        estimate = profile(output)
        print(f"{estimate['count']} measured frames; {estimate['standard_seconds_estimate'] / 60:.1f} min "
              f"and {estimate['standard_bytes_estimate'] / 2**30:.2f} GiB projected at pilot complexity")
    print(f'Completed {args.command} in {perf_counter() - start:.2f} s')


if __name__ == '__main__':
    main()
