#!/usr/bin/env python3
"""Match the fixed OEU-Bench metadata to locally downloaded source videos."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

DATASETS = ('ucf_crime', 'xd_violence', 'CueBench', 'ASHEN')
VIEWS = ('train', 'validation', 'test', 'test_core', 'test_cuebench', 'test_ashen', 'calibration_normal')


def load_records(metadata_dir, view):
    """Verify the released file before loading its records."""
    directory = Path(metadata_dir)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    name = view + '.jsonl'
    info = manifest['files'][name]
    content = (directory / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != info['sha256']:
        raise ValueError('Metadata checksum mismatch: ' + name)
    records = [json.loads(line) for line in content.decode('utf-8').splitlines() if line.strip()]
    if len(records) != info['records'] or len({r['video_id'] for r in records}) != len(records):
        raise ValueError('Metadata record count or unique IDs do not match')
    for row in records:
        rel = Path(row['source_relative_path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Invalid source-relative path')
        if row['dataset'] not in DATASETS:
            raise ValueError('Unknown dataset: ' + row['dataset'])
        duration, fps = float(row['duration']), float(row['fps'])
        if not all(math.isfinite(x) and x > 0 for x in (duration, fps)):
            raise ValueError('Invalid video timing: ' + row['video_id'])
        for lo, hi in row['known_intervals']:
            if not 0 <= lo < hi <= duration + 1e-8:
                raise ValueError('Invalid coverage interval: ' + row['video_id'])
        for event in row['events']:
            lo, hi = event['start'], event['end']
            if not 0 <= lo < hi <= duration + 1e-8:
                raise ValueError('Invalid event interval: ' + row['video_id'])
            if not any(a <= lo + 1e-8 and hi <= b + 1e-8 for a, b in row['known_intervals']):
                raise ValueError('Event outside known coverage: ' + row['video_id'])
    return records


class VideoResolver:
    def __init__(self, roots, allow_size_change=False):
        self.roots = {k: Path(v).expanduser().resolve() for k, v in roots.items() if v}
        self.indices = {}
        self.allow_size_change = allow_size_change

    def resolve(self, row):
        dataset = row['dataset']
        if dataset not in self.roots:
            raise ValueError('Missing local root for ' + dataset)
        root = self.roots[dataset]
        if not root.is_dir():
            raise ValueError('Source directory does not exist: ' + str(root))
        candidate = root / row['source_relative_path']
        if candidate.is_file():
            candidates = [candidate]
        else:
            if dataset not in self.indices:
                index = collections.defaultdict(list)
                for path in root.rglob('*'):
                    if path.is_file() and path.suffix.lower() in ('.mp4', '.avi', '.mkv', '.mov', '.webm'):
                        index[path.name].append(path)
                self.indices[dataset] = index
            candidates = self.indices[dataset].get(row['source_filename'], [])
        if not candidates:
            raise ValueError('Video not found: ' + row['source_filename'])
        matches = [p for p in candidates if p.stat().st_size == row['source_size']]
        if len(matches) == 1:
            return matches[0].resolve()
        if len(matches) > 1:
            raise ValueError('Multiple matching copies; use the original relative layout: ' + row['source_filename'])
        if len(candidates) == 1 and self.allow_size_change:
            return candidates[0].resolve()
        raise ValueError('Source size differs or filename is ambiguous: ' + row['source_filename'])


def check_media(path, row):
    import cv2
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError('Cannot open video')
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if count != row['frame_count'] or not math.isclose(fps, row['fps'], rel_tol=1e-5):
            raise ValueError(f'Temporal metadata differs: frames={count}, fps={fps}')
    finally:
        capture.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata-dir', type=Path, required=True)
    p.add_argument('--view', choices=VIEWS, default='test_core')
    p.add_argument('--ucf-root', type=Path)
    p.add_argument('--xd-root', type=Path)
    p.add_argument('--cue-root', type=Path)
    p.add_argument('--ashen-root', type=Path)
    p.add_argument('--datasets', nargs='+', choices=DATASETS, help='Optional source subset')
    p.add_argument('--check-media', action='store_true', help='Check frame count and fps with OpenCV')
    p.add_argument('--allow-size-change', action='store_true', help='Permit a uniquely named file with different byte size; requires --check-media')
    p.add_argument('--output', type=Path, required=True, help='Local JSONL containing resolved video paths')
    a = p.parse_args()
    if a.allow_size_change and not a.check_media:
        p.error('--allow-size-change requires --check-media')
    if a.output.resolve() == (a.metadata_dir / (a.view + '.jsonl')).resolve():
        p.error('Output must not overwrite the release metadata')
    records = load_records(a.metadata_dir, a.view)
    if a.datasets:
        records = [r for r in records if r['dataset'] in a.datasets]
        if not records:
            p.error('No records match the requested source subset')
    resolver = VideoResolver(dict(zip(DATASETS, (a.ucf_root, a.xd_root, a.cue_root, a.ashen_root))), a.allow_size_change)
    resolved, errors = [], []
    for row in records:
        try:
            path = resolver.resolve(row)
            if a.check_media:
                check_media(path, row)
            resolved.append(dict(row, video_path=str(path)))
        except (ValueError, OSError) as e:
            errors.append({'video_id': row['video_id'], 'reason': str(e)})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'view': a.view, 'expected': len(records), 'matched': len(resolved), 'errors': errors, 'media_checked': a.check_media}
    a.output.with_suffix('.check.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if errors:
        raise SystemExit(f'{len(errors)} unmatched or inconsistent videos. See {a.output.with_suffix(".check.json")}; no manifest was written.')
    payload = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in resolved)
    temporary = a.output.with_name('.' + a.output.name + '.tmp')
    temporary.write_text(payload, encoding='utf-8')
    temporary.replace(a.output)
    print(f'Prepared {len(resolved)} records: {a.output}')


if __name__ == '__main__':
    main()
