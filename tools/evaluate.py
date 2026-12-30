#!/usr/bin/env python3
"""Evaluate causal score streams on the versioned, source-derived online benchmark."""
import argparse, collections, hashlib, json, math
from pathlib import Path
import numpy as np

def _rank_curve(y, scores):
    order = np.argsort(-scores, kind='stable')
    ys, ss = y[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(ss)), len(ss)-1]
    tp = np.cumsum(ys, dtype=np.float64)[ends]
    fp = ends + 1 - tp
    return tp, fp

def average_precision_score(y, scores):
    tp, fp = _rank_curve(y, scores)
    return float(np.sum(np.diff(np.r_[0.0,tp]) / tp[-1] * (tp/(tp+fp))))

def roc_auc_score(y, scores):
    tp, fp = _rank_curve(y, scores)
    tpr=np.r_[0.0,tp/tp[-1]]; fpr=np.r_[0.0,fp/fp[-1]]
    return float(np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])*0.5))

PROTOCOL='online-world-v1-halfopen'

def read(path):
    with open(path,encoding='utf-8') as f:return [json.loads(line) for line in f if line.strip()]

def validate_gt(v):
    if not (v.get('reviewed') is True or (v.get('annotation_status')=='source_imported' and v.get('protocol')==PROTOCOL)):
        raise ValueError('missing annotation provenance: '+v['video_id'])
    duration,fps=float(v['duration']),float(v['fps'])
    if not (math.isfinite(duration) and math.isfinite(fps) and duration>0 and fps>0):raise ValueError('invalid video duration/fps')
    if v.get('coverage') not in ('complete','annotated_intervals'):raise ValueError('no temporal labels for '+v['video_id'])
    events=[(float(e['start']),float(e['end'])) for e in v['events']]
    ranges=v.get('known_intervals',[[0,duration]] if v['coverage']=='complete' else [])
    if not ranges or any(not 0<=s<e<=duration+1e-8 for s,e in ranges+events):raise ValueError('invalid temporal range')
    for s,e in events:
        if not any(lo<=s+1e-8 and e<=hi+1e-8 for lo,hi in ranges):raise ValueError('event outside known annotation')
    if v['label']=='anomaly' and not events:raise ValueError('anomaly with no event')
    if v['label']=='normal' and events:raise ValueError('normal video has anomaly')
    return duration,fps,sorted(events),ranges

def validate_predictions(rows,duration):
    if not rows:raise ValueError('each video needs at least one score')
    ts=np.asarray([float(r['decision_time']) for r in rows]);obs=np.asarray([float(r['observed_until']) for r in rows]);scores=np.asarray([float(r['score']) for r in rows])
    if not all(np.isfinite(x).all() for x in (ts,obs,scores)) or np.any(np.diff(ts)<=0) or np.any(ts<0) or np.any(ts>=duration) or np.any(obs<0) or np.any(obs>ts+1e-9):raise ValueError('invalid times or noncausal observation')
    if np.any(scores<0) or np.any(scores>1):raise ValueError('use calibrated/probability score in [0,1]; freeze any transform on validation')
    return ts,scores

def alarm_intervals(ts,scores,duration,threshold):
    result=[];start=0.0 if threshold<=0 else None
    for t,s in zip(ts,scores):
        if s>=threshold and start is None:start=float(t)
        elif s<threshold and start is not None:result.append((start,float(t)));start=None
    if start is not None:result.append((start,duration))
    return result

def match_windows(windows,alarms):
    # Maximum-cardinality matching avoids greedy undercount when one long alarm overlaps several events.
    adjacency=[[i for i,(s,e) in enumerate(alarms) if s<hi and e>lo] for lo,hi in windows]
    assigned={}
    def augment(event,seen):
        for alarm in adjacency[event]:
            if alarm in seen:continue
            seen.add(alarm)
            if alarm not in assigned or augment(assigned[alarm],seen):assigned[alarm]=event;return True
        return False
    for event in range(len(windows)):augment(event,set())
    return {event:alarm for alarm,event in assigned.items()}

def match_start_windows(windows, alarms):
    """One-to-one matching of new alarm starts to half-open event windows."""
    adjacency = [[i for i, (start, _) in enumerate(alarms) if lo <= start < hi] for lo, hi in windows]
    assigned = {}
    def augment(event, seen):
        for alarm in adjacency[event]:
            if alarm in seen:
                continue
            seen.add(alarm)
            if alarm not in assigned or augment(assigned[alarm], seen):
                assigned[alarm] = event
                return True
        return False
    for event in range(len(windows)):
        augment(event, set())
    return {event: alarm for alarm, event in assigned.items()}

def evaluate(ground_truth,predictions,threshold,initial_score=0.0):
    if not math.isfinite(threshold) or initial_score!=0:raise ValueError('invalid threshold or initial score')
    byid=collections.defaultdict(list)
    for r in predictions:byid[r['video_id']].append(r)
    ids=[v['video_id'] for v in ground_truth]
    if not ids or len(ids)!=len(set(ids)) or set(ids)!=set(byid):raise ValueError('GT and predicted video IDs must match exactly, with unique GT IDs')
    out=collections.defaultdict(lambda:{'y':[],'score':[],'frames':0,'known':0,'reported':0,'events':0,'recall':{1:0,3:0,5:0},'strict':{1:0,3:0,5:0},'matched_events':0,'warning':{1:0,3:0,5:0},'warning_eligible':{1:0,3:0,5:0},'delays':[],'normal_hours':0.,'false_alarms':0,'normal_alarm_seconds':0.,'videos':0})
    for v in ground_truth:
        duration,fps,events,ranges=validate_gt(v);ts,scores=validate_predictions(byid[v['video_id']],duration)
        count=int(v.get('frame_count',math.ceil(duration*fps)))
        times=np.arange(count,dtype=np.float64)/fps;times=times[times<duration]
        index=np.searchsorted(ts,times,side='right')-1
        held=np.full(len(times),initial_score,dtype=np.float64);provided=index>=0;held[provided]=scores[index[provided]]
        known=np.zeros(len(times),dtype=bool);y=np.zeros(len(times),dtype=np.uint8)
        for s,e in ranges:known|=(times>=s)&(times<e)
        for s,e in events:y[(times>=s)&(times<e)]=1
        b=out[v['dataset']];b['videos']+=1;b['frames']+=len(times);b['known']+=int(known.sum());b['reported']+=int((provided&known).sum());b['y'].append(y[known]);b['score'].append(held[known]);b['events']+=len(events)
        alarms=alarm_intervals(ts,scores,duration,threshold)
        for k in (1,3,5):
            windows=[(s,min(e,s+k+1e-9)) for s,e in events];b['recall'][k]+=len(match_windows(windows,alarms));b['strict'][k]+=len(match_start_windows(windows,alarms))
            # Pre-onset warning must START in the warning window; ongoing prehistory alarms do not qualify.
            eligible=[(s-k,s) for s,e in events if s>=k and not any(max(s-k,ps)<min(s,pe) for ps,pe in events if ps<s)]
            starts=[(s,min(s+1e-9,duration)) for s,e in alarms]
            b['warning_eligible'][k]+=len(eligible);b['warning'][k]+=len(match_windows(eligible,starts))
        matched=match_windows(events,alarms)
        b['matched_events']+=len(matched)
        new_starts=match_start_windows(events,alarms)
        b['delays'].extend(alarms[i][0]-events[j][0] for j,i in new_starts.items())
        if v['coverage']=='complete' and v['label']=='normal':
            b['normal_hours']+=duration/3600;b['false_alarms']+=len(alarms);b['normal_alarm_seconds']+=sum(e-s for s,e in alarms)
    pooled=out['pooled']
    for name,b in list(out.items()):
        if name=='pooled':continue
        for key in ('y','score','delays'):pooled[key].extend(b[key])
        for key in ('frames','known','reported','events','matched_events','normal_hours','false_alarms','normal_alarm_seconds','videos'):pooled[key]+=b[key]
        for key in ('recall','strict','warning','warning_eligible'):
            for k in (1,3,5):pooled[key][k]+=b[key][k]
    result={}
    for name,b in out.items():
        y=np.concatenate(b['y']);score=np.concatenate(b['score']);n=b['events'];normal=b['normal_hours']
        result[name]={'videos':b['videos'],'evaluated_frames':b['known'],'known_frame_fraction':b['known']/b['frames'],
            'score_coverage_of_known_frames':b['reported']/b['known'] if b['known'] else None,'startup_policy':'initial score is included before first output',
            'frame_ap':float(average_precision_score(y,score)) if y.size and y.sum() else None,
            'frame_auc':float(roc_auc_score(y,score)) if y.size and len(np.unique(y))==2 else None,
            'event_count':n,'event_recall_seconds':{str(k):b['recall'][k]/n if n else None for k in (1,3,5)},
            'pre_onset_warning_recall_seconds':{str(k):b['warning'][k]/b['warning_eligible'][k] if b['warning_eligible'][k] else None for k in (1,3,5)},
            'pre_onset_warning_eligible_events':{str(k):b['warning_eligible'][k] for k in (1,3,5)},
            'strict_event_recall_seconds':{str(k):b['strict'][k]/n if n else None for k in (1,3,5)},
            'delay_matched_event_count':len(b['delays']),
            'event_miss_rate':1-b['matched_events']/n if n else None,'median_detection_delay_s':float(np.median(b['delays'])) if b['delays'] else None,
            'normal_hours':normal,'false_alarm_count':b['false_alarms'],'false_alarms_per_hour':b['false_alarms']/normal if normal else None,
            'normal_alarm_time_fraction':b['normal_alarm_seconds']/(normal*3600) if normal else None}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--ground-truth',type=Path,required=True);p.add_argument('--predictions',type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--threshold',type=float);group.add_argument('--calibration',type=Path)
    p.add_argument('--initial-score',type=float,default=0.0,choices=[0.0]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    threshold=a.threshold
    if a.calibration:
        cfg=json.loads(a.calibration.read_text());threshold=cfg['threshold']
        if cfg['calibration_split']!='validation':raise ValueError('threshold must be fitted on validation')
    result={'protocol':PROTOCOL,'threshold':threshold,'initial_score':a.initial_score,'ground_truth_sha256':hashlib.sha256(a.ground_truth.read_bytes()).hexdigest(),
            'predictions_sha256':hashlib.sha256(a.predictions.read_bytes()).hexdigest(),'results':evaluate(read(a.ground_truth),read(a.predictions),threshold,a.initial_score)}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print(json.dumps(result['results'],ensure_ascii=False))
if __name__=='__main__':main()
