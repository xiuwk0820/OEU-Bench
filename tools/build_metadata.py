#!/usr/bin/env python3
"""Rebuild the OEU-Bench evaluation views locally from provider annotations."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

MANIFEST_SHA = 'd6bd41955b3027e3f52eda9270aecc39ae1263b73f6359bd670b6fa4e3527137'
CUE = 'https://huggingface.co/datasets/CueBench/CueBench/resolve/96f8acce70d8cc2d5dc54d42cad8926307c5dcd7/'
SOURCES = {
    'ucf.txt': ('https://raw.githubusercontent.com/WaqasSultani/AnomalyDetectionCVPR2018/8aa957cdaa7eac821e07115fe63920c3b07da59d/Temporal_Anomaly_Annotation.txt',
                '3b9542413f2ed9e94f73bf0488c151b3d7d595a8d2ad30f524e9243a2ae2a17c'),
    'xd.txt': ('https://roc-ng.github.io/XD-Violence/images/annotations.txt',
               '27b583ba06fe2e096d7e3d281845365c3b24de7e30797ae5c1ec771667e04c2f'),
    'cue_train.json': (CUE + 'train_cue_reason.json',
                       'd59b531a19ae44327f9cbc067e063cb923e9da7a02efeab9b607d7e6bacee7ce'),
    'cue_test.json': (CUE + 'test_cue_reason.json',
                      '73d5b388d8bd80eb669a4cf69ade6795fb8596966bc7baae2b620099846a3548'),
    'ashen.txt': ('https://huggingface.co/datasets/dead4556/ASHEN-Dataset/resolve/c694ab09a61456d5f9e2c32969d47ef2f49d8eac/splits_v2_native/Temporal_Anomaly_Annotation_for_Testing_Videos.txt',
                  '8f244faec012dea05c857ed005b4bec376391adbfc036a4a359f6180575c520e'),
}


def check(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch for {name}. Check the file and release version.')
    return data


def fetch_sources(directory, download):
    directory.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, (url, digest) in SOURCES.items():
        path = directory / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f'Provide {path} from {url} or use --download.')
            print(f'Fetching {name} from its provider')
            with urlopen(url, timeout=90) as response:
                data = check(response.read(), digest, name)
            path.write_bytes(data)
        result[name] = check(path.read_bytes(), digest, name).decode('utf-8-sig')
    return result


def frame_pairs(text, has_category):
    result = {}
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        name = fields[0].removesuffix('.mp4')
        bounds = list(map(int, fields[2 if has_category else 1:]))
        if len(bounds) % 2 or name in result:
            raise ValueError(f'Invalid source row for {name}')
        result[name] = [(a, b) for a, b in zip(bounds[::2], bounds[1::2]) if (a, b) != (-1, -1)]
    return result


def merge(ranges):
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def cue_ranges(annotations, duration):
    positive, negative = [], []
    for item in annotations:
        for span in item['timestamp'].split(','):
            endpoints = []
            for stamp in span.strip().split('-'):
                minutes, seconds = map(int, stamp.split(':'))
                endpoints.append(float(60 * minutes + seconds))
            a, b = endpoints
            if not 0 <= a < b <= duration:
                raise ValueError('Invalid CueBench interval')
            (positive if item['anomaly'] else negative).append((a, b))
    if any(max(a, c) < min(b, d) for a, b in positive for c, d in negative):
        raise ValueError('Contradictory CueBench labels')
    return merge(positive), merge(positive + negative)


def build_record(r, frames, cue):
    dataset, name = r['dataset'], r['source_filename']
    test = r['split'] == 'test'
    spans, known, note = [], [], ''
    coverage, scope = 'none', 'video'
    if dataset == 'CueBench':
        spans, known = cue_ranges(cue[r['source_split'], name], r['duration'])
        coverage = scope = 'annotated_intervals'
        normal = not spans
    else:
        # Retained ASHEN clips are all from its anomaly directory.
        normal = {'ucf_crime': 'normal' in name.lower(), 'xd_violence': '_label_A' in name,
                  'ASHEN': r['source_relative_path'].startswith('normal/')}[dataset]
        if test:
            coverage, known = 'complete', [[0.0, r['duration']]]
            for a, b in frames[dataset].get(name.removesuffix('.mp4'), []):
                if b > r['frame_count'] and dataset == 'ucf_crime':
                    b = r['frame_count']
                    note = 'endpoint_clipped_to_metadata_frame_count'
                if not 0 <= a < b <= r['frame_count']:
                    raise ValueError(f'Invalid interval for {name}')
                spans.append([a / r['fps'], b / r['fps']])
            if normal == bool(spans):
                raise ValueError(f'Label and event intervals disagree for {name}')
    # Preserve field order for byte-exact comparison with the evaluation files.
    out = {k: r[k] for k in ('video_id', 'dataset', 'split', 'source_split')}
    out.update(label='normal' if normal else 'anomaly', label_scope=scope,
               protocol='online-world-v1-halfopen', annotation_status='source_imported',
               coverage=coverage, events=[dict(start=a, end=b) for a, b in spans],
               known_intervals=known)
    out.update({k: r[k] for k in ('fps', 'frame_count', 'duration', 'source_size')})
    if test and dataset != 'CueBench':
        out['conversion_notes'] = note
    out.update(source_relative_path=r['source_relative_path'], source_filename=name,
               conversion_notes=note)
    return out


def build_views(index, sources):
    frames = {d: frame_pairs(sources[f], d != 'xd_violence')
              for d, f in [('ucf_crime', 'ucf.txt'), ('xd_violence', 'xd.txt'), ('ASHEN', 'ashen.txt')]}
    cue = {(s, v['video_name']): v['annotations'] for s in ('train', 'test')
           for v in json.loads(sources[f'cue_{s}.json'])}
    views = {s: [build_record(r, frames, cue) for r in rows] for s, rows in index.items()}
    for name, datasets in [('core', ('ucf_crime', 'xd_violence')), ('cuebench', ('CueBench',)),
                           ('ashen', ('ASHEN',))]:
        views['test_' + name] = [r for r in views['test'] if r['dataset'] in datasets]
    views['calibration_normal'] = [
        dict(r, coverage='complete', known_intervals=[[0.0, r['duration']]])
        for r in views['validation'] if r['coverage'] == 'none' and r['label'] == 'normal']
    return views


def encode(rows):
    return ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n' for r in rows).encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index-dir', type=Path, default=Path('data/index'))
    p.add_argument('--source-dir', type=Path, default=Path('data/upstream'))
    p.add_argument('--output-dir', type=Path, default=Path('data/oeu'))
    p.add_argument('--download', action='store_true', help='Fetch missing annotations from original providers')
    args = p.parse_args()
    if args.output_dir.resolve() in {args.index_dir.resolve(), args.source_dir.resolve()}:
        p.error('Choose a separate output directory')
    meta = json.loads(check((args.index_dir / 'manifest.json').read_bytes(), MANIFEST_SHA, 'manifest.json'))
    index = {}
    for name, info in meta['files'].items():
        data = check((args.index_dir / name).read_bytes(), info['sha256'], name)
        if name.endswith('_index.jsonl'):
            index[name.removesuffix('_index.jsonl')] = [json.loads(line) for line in data.splitlines()]
    views = build_views(index, fetch_sources(args.source_dir, args.download))
    payloads = {}
    for name, rows in views.items():
        key = name + '.jsonl'
        payloads[key] = check(encode(rows), meta['local_views'][key]['sha256'], key)
        print(f'{key}: {len(rows)} records verified')
    meta['files'] = meta.pop('local_views')
    meta['format'] = 'oeu-local-v1'
    payloads['manifest.json'] = (json.dumps(meta, indent=2) + '\n').encode()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
        for name, data in payloads.items():
            target = args.output_dir / name
            if target.exists() and target.read_bytes() != data:
                raise FileExistsError(f'Choose a fresh output directory. Existing file differs: {target}')
            (Path(tmp) / name).write_bytes(data)
        for name in payloads:
            (Path(tmp) / name).replace(args.output_dir / name)


if __name__ == '__main__':
    main()
