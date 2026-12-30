"""Portable frozen-feature loading, causal windows, and label-aware training sampling."""
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch

HORIZONS = (1, 3, 5)

def read(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]

def feature_path(directory, video_id):
    key = hashlib.sha256(video_id.encode()).hexdigest()
    return Path(directory) / key[:2] / (key + '.npz')

class Features:
    def __init__(self, directory, keep=48):
        self.directory, self.keep, self.cache = Path(directory), keep, OrderedDict()
    def get(self, row):
        key = row['video_id']
        if key not in self.cache:
            with np.load(feature_path(self.directory, key), allow_pickle=False) as z:
                if str(z['video_id']) != key:
                    raise ValueError('Feature identity mismatch: ' + key)
                x = z['features']
                if x.ndim == 3:
                    x = x[:, 0, :]
                x = np.asarray(x, dtype=np.float32)
                t = np.asarray(z['decision_time'], dtype=np.float64)
                observed = np.asarray(z['observed_until'], dtype=np.float64)
                if x.shape != (len(t), 512) or not np.isfinite(x).all():
                    raise ValueError('Expected finite 512-dimensional CLIP features')
                if len(t) and (not np.allclose(t, np.arange(1., len(t)+1)) or t[-1] >= row['duration']):
                    raise ValueError('Expected completed integer-second observations')
                if observed.shape != t.shape or not np.isfinite(observed).all() or np.any(observed > t+1e-9):
                    raise ValueError('Noncausal feature timestamps')
                self.cache[key] = x, t, observed
            if len(self.cache) > self.keep:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]
    def windows(self, row, ends):
        x, _, _ = self.get(row)
        ends = np.asarray(ends, dtype=np.int64)
        if not len(x) or np.any(ends < 0) or np.any(ends >= len(x)):
            raise ValueError('Invalid feature endpoint')
        pos = np.maximum(ends[:, None] - np.arange(31, -1, -1)[None], 0)
        return x[pos]

def validity(ends, device):
    return torch.as_tensor(np.asarray(ends)[:, None] >= np.asarray(HORIZONS)[None], device=device)

def endpoints(n, count, rng):
    if n < 1:
        raise ValueError('No integer-second observation in video')
    bounds = np.linspace(0, n, count+1).astype(int)
    return np.array([rng.integers(lo, hi) if hi > lo else min(lo, n-1) for lo, hi in zip(bounds[:-1], bounds[1:])])

def temporal_batch(rows, features, rng, device, count=16):
    for _ in range(100):
        row = rows[int(rng.integers(len(rows)))]
        x, times, _ = features.get(row)
        known = np.zeros(len(times), dtype=bool)
        label = np.zeros(len(times), dtype=np.float32)
        for lo, hi in row['known_intervals']:
            known |= (times >= lo) & (times < hi)
        for event in row['events']:
            label[(times >= event['start']) & (times < event['end'])] = 1.
        idx = np.flatnonzero(known)
        if len(idx):
            break
    else:
        raise ValueError('No known training endpoints')
    pos, neg = idx[label[idx] > 0], idx[label[idx] == 0]
    if len(pos) and len(neg):
        a = count//2
        ends = np.r_[rng.choice(pos,a,replace=len(pos)<a), rng.choice(neg,count-a,replace=len(neg)<count-a)]
    else:
        ends = rng.choice(idx,count,replace=len(idx)<count)
    return torch.from_numpy(features.windows(row,ends)).to(device), ends, torch.from_numpy(label[ends]).to(device)
