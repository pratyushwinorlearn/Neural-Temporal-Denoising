"""Package local release assets and verify silent clips and repository links."""

import hashlib
import io
import json
import re
import shutil
import subprocess
import zipfile

from PIL import Image, ImageDraw

from ntd.pilot_data import ROOT, atomic_json, frame_path
from ntd.benchmark import BENCHMARKS
from ntd.corpus import ARTIFACTS, DATASET, FRAMES, MANIFEST, SEQUENCES, metadata
from ntd.model import ARM_NAMES
from ntd.previews import title
from ntd.release_audit import audit
from ntd.showcase import ASSETS, VIDEO

RELEASE = ARTIFACTS / 'release'


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def zip_files(path, files):
    files = [*files, (ROOT / 'LICENSE', 'LICENSE'), (ROOT / 'NOTICE.md', 'NOTICE.md')]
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


def replay_files(locked):
    sequence = MANIFEST['showcase'][0]
    index = DATASET / 'index-all.json'
    expected = next(row['source_sha256'] for row in json.loads(index.read_text(encoding='utf-8'))['sequences']
                    if row['sequence'] == sequence)
    files = [(index, index.relative_to(ROOT).as_posix())]
    for frame, source_sha in zip(FRAMES, expected, strict=True):
        assert metadata(DATASET, SEQUENCES[sequence], frame)['sha256'] == source_sha
        path = frame_path(DATASET, sequence, frame)
        files.extend((item, item.relative_to(ROOT).as_posix()) for item in (path, path.with_suffix('.json')))
    note = (f"# Replay clip\n\n{sequence}, 24 original held-out frames for the {locked['selected_temporal']} "
            "checkpoint. The saved index also records the 960-frame corpus identity. "
            "Extract at the repository root alongside ntd-checkpoints.zip and follow the repository README.\n")
    files.append((note.encode('utf-8'), 'artifacts/dataset/REPLAY_SAMPLE.md'))
    return files


def linkedin_files(rows, selected, report):
    fixed = next(row for method, row in rows.items() if method.startswith('fixed_'))
    gated = rows[selected]
    gain = '–'.join(str(round(case['reduction_percent'])) for case in report['headline'])
    slide = Image.new('RGBA', (1280, 720))
    draw = ImageDraw.Draw(slide)
    title(draw, (40, 38), 'Neural Temporal Denoising', 46)
    title(draw, (40, 104), '2 spp Cycles renders · 960-frame study · 2.50M-parameter U-Net', 26, '#b8cada')
    title(draw, (40, 535), f'{gain}% lower warped temporal error vs. the framewise U-Net', 33, '#9cddd0')
    title(draw, (40, 601), f"Gated U-Net  {gated['psnr_db']:.2f} dB  ·  {gated['total_ms']:.1f} ms/frame", 25)
    title(draw, (40, 644), f"Fixed OIDN 2.4.1 blend  {fixed['psnr_db']:.2f} dB  ·  {fixed['total_ms']:.1f} ms/frame", 25)
    overlay = io.BytesIO()
    slide.save(overlay, 'PNG')

    video = RELEASE / 'ntd-linkedin.mp4'
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is required for the LinkedIn video')
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(VIDEO / 'ntd_showcase.mp4'),
                    '-f', 'image2pipe', '-i', 'pipe:0', '-filter_complex',
                    '[0:v]scale=1216:-2,pad=1280:720:(ow-iw)/2:174:color=0x141c25[base];[base][1:v]overlay',
                    '-t', '12', '-an', '-c:v', 'libx264', '-crf', '22', '-threads', '2',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)],
                   input=overlay.getvalue(), check=True)
    cover = RELEASE / 'ntd-linkedin-cover.jpg'
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-ss', '0.5', '-i', str(video),
                    '-frames:v', '1', '-q:v', '2', str(cover)], check=True)
    streams = json.loads(subprocess.check_output([
        shutil.which('ffprobe'), '-v', 'error', '-show_entries', 'stream=codec_type,width,height,nb_frames,duration',
        '-of', 'json', str(video),
    ], text=True))['streams']
    assert streams == [{'codec_type': 'video', 'width': 1280, 'height': 720,
                        'duration': '12.000000', 'nb_frames': '288'}]
    caption = (
        "# LinkedIn draft\n\n"
        "I built a 960-frame Blender Cycles dataset to test whether a small U-Net could use earlier frames "
        "to reduce flicker. On ten held-out clips at 2 samples per pixel, a 2.50M-parameter gated U-Net "
        f"cut warped temporal error by {gain}% against the framewise U-Net across two seeds.\n\n"
        f"The gated pipeline averaged {gated['total_ms']:.1f} ms per frame including rendering and scored "
        f"{gated['psnr_db']:.2f} dB PSNR. Fixed blending with OIDN 2.4.1 took {fixed['total_ms']:.1f} ms and "
        f"had the highest PSNR at {fixed['psnr_db']:.2f} dB. At 4 spp the second seed lost "
        f"{-report['second_seed_4spp_psnr_delta_db']:.2f} dB against the framewise model.\n\n"
        "The silent clip compares four scenes from the held-out set.\n"
    )
    return [(video, video.name), (cover, cover.name), (caption.encode('utf-8'), 'LINKEDIN_POST.md')]


def main():
    RELEASE.mkdir(parents=True, exist_ok=True)
    report = audit()
    atomic_json(BENCHMARKS / 'release_audit.json', report)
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
    for name in ('raw', 'oidn', f"fixed_{lock['blend_alpha']:.2f}", 'spatial', selected):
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
    training_state = []
    for folder, arms in (('models', ARM_NAMES), ('models-replication', ('spatial', selected))):
        path = ARTIFACTS / folder / 'dataset_lock.json'
        weights.append((path, path.relative_to(ROOT).as_posix()))
        for arm in arms:
            for name in ('best.pt', 'summary.json'):
                path = ARTIFACTS / folder / arm / name
                weights.append((path, path.relative_to(ROOT).as_posix()))
            for name in ('latest.pt', 'curve.jsonl'):
                path = ARTIFACTS / folder / arm / name
                training_state.append((path, path.relative_to(ROOT).as_posix()))
    assets = [(path, path.relative_to(ROOT).as_posix()) for path in ASSETS.rglob('*') if path.is_file()]
    packages = [zip_files(RELEASE / 'ntd-showcase.zip', showcase),
                zip_files(RELEASE / 'ntd-checkpoints.zip', weights),
                zip_files(RELEASE / 'ntd-demo-assets.zip', assets),
                zip_files(RELEASE / 'ntd-replay-sample.zip', replay_files(lock)),
                zip_files(RELEASE / 'ntd-training-state.zip', training_state),
                zip_files(RELEASE / 'ntd-linkedin.zip', linkedin_files(rows, selected, report))]
    (RELEASE / 'SHA256SUMS.txt').write_text(
        ''.join(f"{p['sha256']}  {p['name']}\n" for p in packages), encoding='utf-8')
    atomic_json(BENCHMARKS / 'release_assets.json', {'packages': packages, 'silent_clips': clips})
    draft = [
        '# Neural Temporal Denoising',
        '',
        'v1.0.0. The original project software is MIT-licensed. See NOTICE.md for the release artifacts and dependency licenses.',
        '',
        'This release compares a 2.50M-parameter gated U-Net with a matched framewise model on held-out '
        'clips from a 960-frame Cycles dataset. At 2 spp the gate cut warped temporal error by 54–57% '
        'across two seeds. Fixed OIDN 2.4.1 blending scored 33.50 dB, against 28.05 dB for the gate. '
        'Render and reconstruction averaged 78.95 ms and 41.66 ms per frame, respectively. '
        'At 4 spp, the second-seed gated model lost 0.41 dB versus the framewise control.',
        '',
        '## Files to attach',
        '',
        '- ntd-checkpoints.zip and ntd-replay-sample.zip for the frozen one-clip replay.',
        '- ntd-training-state.zip for optional verification of the six final AdamW states and training logs.',
        '- ntd-demo-assets.zip for the local viewer.',
        '- ntd-showcase.zip for silent benchmark clips and figures.',
        '- ntd-linkedin.zip for the 12-second social video, cover, and draft caption.',
        '- SHA256SUMS.txt for verification.',
        '',
        'See the repository README for setup and FINAL_REPORT.md for the methods and results.',
    ]
    (RELEASE / 'GITHUB_RELEASE_DRAFT.md').write_text('\n'.join(draft) + '\n', encoding='utf-8')
    for name in ('README.md', 'FINAL_REPORT.md', 'NOTICE.md'):
        verify_links(ROOT / name)
    print('Verified release file links, silent clips, and six ZIPs')


if __name__ == '__main__':
    main()
