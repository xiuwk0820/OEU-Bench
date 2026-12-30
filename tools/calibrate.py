#!/usr/bin/env python3
"""Select the lowest exact score breakpoint meeting normal-development alarm budgets."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
from evaluate import read, validate_predictions, alarm_intervals

def calibrate(gt, predictions, max_fa=1.662, max_fraction=.01):
    if not np.isfinite(max_fa) or max_fa < 0 or not 0 <= max_fraction <= 1:
        raise ValueError('Invalid alarm budget')
    if not gt or any(v['split']!='validation' or v['label']!='normal' or v['coverage']!='complete' for v in gt):
        raise ValueError('Calibration requires fully normal development videos')
    by=collections.defaultdict(list)
    for r in predictions:by[r['video_id']].append(r)
    if len({v['video_id'] for v in gt}) != len(gt) or set(by)!={v['video_id'] for v in gt}:
        raise ValueError('Calibration video IDs must match exactly')
    values=[];previous=[];weights=[];streams=[];duration=0.
    for v in gt:
        t,s=validate_predictions(by[v['video_id']],v['duration'])
        if t[0]>0:t=np.r_[0.,t];s=np.r_[0.,s]
        streams.append((t,s,v['duration']))
        values.extend(s);previous.extend(np.r_[-np.inf,s[:-1]])
        weights.extend(np.diff(np.r_[t,v['duration']]))
        duration+=v['duration']
    s=np.array(values);prev=np.array(previous);d=np.array(weights)
    order=np.argsort(s);sv=s[order];cum=np.r_[0.,np.cumsum(d[order])]
    intersections=np.sort(np.minimum(s,prev))
    candidates=np.unique(np.r_[0.,np.nextafter(s,np.inf),np.nextafter(1.,np.inf)])
    indices=np.searchsorted(sv,candidates,side='left')
    starts=(len(s)-indices)-(len(intersections)-np.searchsorted(intersections,candidates,side='left'))
    fraction=(cum[-1]-cum[indices])/duration
    rate=starts*3600/duration
    eligible=np.flatnonzero((rate<=max_fa)&(fraction<=max_fraction))
    if not len(eligible):raise ValueError('No feasible threshold')
    i=eligible[0];threshold=float(candidates[i])
    alarms=[alarm_intervals(t,x,duration_i,threshold) for t,x,duration_i in streams]
    actual=sum(b-a for group in alarms for a,b in group)/duration
    if sum(map(len,alarms))!=starts[i] or abs(actual-fraction[i])>1e-8:
        raise AssertionError('Exact breakpoint calculation differs from reconstructed alarms')
    return {'threshold':threshold,'calibration_split':'validation','method':'lowest feasible exact score breakpoint',
            'max_false_alarms_per_hour':max_fa,'max_alarm_time_fraction':max_fraction,
            'validation_false_alarms_per_hour':float(rate[i]),'validation_alarm_time_fraction':actual,
            'normal_videos':len(gt),'normal_hours':duration/3600}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--max-fa-per-hour',type=float,default=1.662)
    p.add_argument('--max-alarm-time-fraction',type=float,default=.01)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=calibrate(read(a.manifest),read(a.predictions),a.max_fa_per_hour,a.max_alarm_time_fraction)
    result.update(manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),predictions_sha256=hashlib.sha256(a.predictions.read_bytes()).hexdigest())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
