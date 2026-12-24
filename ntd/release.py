"""Package local release assets and verify silent clips and repository links."""

import hashlib
import json
import re
import shutil
import subprocess
import zipfile

from ntd.pilot_data import ROOT, atomic_json
from ntd.benchmark import BENCHMARKS
from ntd.corpus import ARTIFACTS, MANIFEST
from ntd.model import ARM_NAMES
from ntd.showcase import ASSETS, VIDEO

RELEASE = ARTIFACTS / 'release'


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def zip_files(path, files):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        for source, destination in sorted(files, key=lambda x: x[1]):
            entry = zipfile.ZipInfo(destination, date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(entry, source if isinstance(source, bytes) else source.read_bytes())
    with zipfile.ZipFile(path) as bundle:
        if bundle.testzip() is not None:
            raise ValueError(f'Invalid ZIP {path.name}')
    return {'name': path.name, 'sha256': file_sha256(path), 'bytes': path.stat().st_size}


def verify_links(doc):
    for target in re.findall(r'\]\(([^)\n]+)\)', doc.read_text(encoding='utf-8')):
        if target.startswith(('https://', 'http://', '#')):
            continue
        path = doc.parent / target.strip('<>').split('#')[0]
        if not path.exists():
            raise FileNotFoundError(f'{doc.name}: {target}')


def verify_clips():
    ffprobe = shutil.which('ffprobe')
    if not ffprobe:
        raise RuntimeError('ffprobe is required for the release check')
    records = []
    for name in [*MANIFEST['showcase'], 'ntd_showcase']:
        path = VIDEO / f'{name}.mp4'
        result = subprocess.check_output([
            ffprobe, '-v', 'error', '-show_entries', 'stream=codec_type,nb_frames,r_frame_rate',
            '-of', 'json', str(path),
        ], text=True)
        metadata = json.loads(result)['streams']
        count = str(24 * 3 * len(MANIFEST['showcase'])) if name == 'ntd_showcase' else '24'
        if metadata != [{'codec_type': 'video', 'r_frame_rate': '24/1', 'nb_frames': count}]:
            raise ValueError(f'Unexpected clip streams: {path}')
        records.append({'file': path.name, **metadata[0], 'sha256': file_sha256(path)})
    return records


def main():
    RELEASE.mkdir(parents=True, exist_ok=True)
    clips = verify_clips()
    figures = ROOT / 'docs/figures'
    screenshots = list(figures.glob('demo_*.jpg'))
    if not screenshots:
        raise FileNotFoundError('Capture and save the browser screenshots before release packaging')
    showcase = [(VIDEO / item['file'], f"clips/{item['file']}") for item in clips]
    showcase += [(p, f'figures/{p.name}') for p in [*figures.glob('*.png'), *screenshots]]
    lock = json.loads((BENCHMARKS / 'locked_selection.json').read_text(encoding='utf-8'))
    test = json.loads((BENCHMARKS / 'test_summary.json').read_text(encoding='utf-8'))
    selected = lock['selected_temporal']
    rows = {r['method']: r for r in test['aggregate'] if r['spp'] == 2}
    summary = ['# Neural Temporal Denoising', '',
               '[Watch the 12-second silent comparison](clips/ntd_showcase.mp4) of four held-out clips.', '',
               'Scores are averages over ten test sequences at 2 spp, using independent 256 spp renders as references.', '',
               '| Method | PSNR (dB) | SSIM | Warped temporal MAE | Render + reconstruction (ms) |',
               '| --- | ---: | ---: | ---: | ---: |']
    for name in ('raw', 'oidn', 'spatial', selected):
        r = rows[name]
        summary.append(f"| {name} | {r['psnr_db']:.2f} | {r['ssim']:.3f} | {r['warped_temporal_mae']:.4f} | {r['total_ms']:.1f} |")
    summary += ['', '[Full results by sample budget, method, and sequence](test_summary.json).', '']
    showcase += [('\n'.join(summary).encode('utf-8'), 'README.md'),
                 (BENCHMARKS / 'test_summary.json', 'test_summary.json')]
    weights = [(BENCHMARKS / 'locked_selection.json', 'benchmarks/locked_selection.json'),
               (BENCHMARKS / 'replication_lock.json', 'benchmarks/replication_lock.json'),
               (ROOT / 'configs/experiment.json', 'configs/experiment.json'),
               (ROOT / 'configs/replication.json', 'configs/replication.json'),
               (ROOT / 'configs/dataset_manifest.json', 'configs/dataset_manifest.json')]
    for folder, arms in (('models', ARM_NAMES), ('models-replication', ('spatial', selected))):
        path = ARTIFACTS / folder / 'dataset_lock.json'
        weights.append((path, path.relative_to(ROOT).as_posix()))
        for arm in arms:
            for name in ('best.pt', 'summary.json'):
                path = ARTIFACTS / folder / arm / name
                weights.append((path, path.relative_to(ROOT).as_posix()))
    assets = [(path, path.relative_to(ROOT).as_posix()) for path in ASSETS.rglob('*') if path.is_file()]
    packages = [zip_files(RELEASE / 'ntd-showcase.zip', showcase),
                zip_files(RELEASE / 'ntd-checkpoints.zip', weights),
                zip_files(RELEASE / 'ntd-demo-assets.zip', assets)]
    (RELEASE / 'SHA256SUMS.txt').write_text(
        ''.join(f"{p['sha256']}  {p['name']}\n" for p in packages), encoding='utf-8')
    atomic_json(BENCHMARKS / 'release_assets.json', {'packages': packages, 'silent_clips': clips})
    for name in ('README.md', 'FINAL_REPORT.md'):
        verify_links(ROOT / name)
    print('Verified release file links, video streams, and three local ZIPs')


if __name__ == '__main__':
    main()
