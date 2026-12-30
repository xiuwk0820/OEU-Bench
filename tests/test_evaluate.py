import importlib.util
from pathlib import Path
import unittest
import numpy as np
spec=importlib.util.spec_from_file_location('evaluate',Path(__file__).resolve().parents[1]/'tools/evaluate.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def gt(name='v',dataset='test'):
 return {'video_id':name,'dataset':dataset,'duration':10,'fps':1,'frame_count':10,'coverage':'complete','label':'anomaly','events':[{'start':4,'end':7}],'known_intervals':[[0,10]],'annotation_status':'source_imported','protocol':m.PROTOCOL}
def scores(values,name='v'):
 return [{'video_id':name,'decision_time':t,'observed_until':t,'score':v} for t,v in values]
class MetricTests(unittest.TestCase):
 def test_preonset_alarm_covers_but_does_not_trigger(self):
  r=m.evaluate([gt()],scores([(0,0),(2,1),(8,0)]),.5)['pooled']
  self.assertEqual(r['event_recall_seconds']['1'],1)
  self.assertEqual(r['strict_event_recall_seconds']['5'],0)
  self.assertEqual(r['event_miss_rate'],0)
  self.assertIsNone(r['median_detection_delay_s'])
 def test_postonset_delay_and_short_response_window(self):
  r=m.evaluate([gt()],scores([(0,0),(6,1),(8,0)]),.5)['pooled']
  self.assertEqual(r['strict_event_recall_seconds']['1'],0)
  self.assertEqual(r['strict_event_recall_seconds']['3'],1)
  self.assertEqual(r['median_detection_delay_s'],2)
 def test_one_alarm_cannot_cover_two_events(self):
  windows=[(1,3),(4,6)];alarms=[(0,8)]
  self.assertEqual(len(m.match_windows(windows,alarms)),1)
  self.assertEqual(len(m.match_start_windows(windows,alarms)),0)
 def test_causal_and_score_ties(self):
  self.assertAlmostEqual(m.average_precision_score(np.array([0,1]),np.array([.4,.4])),.5)
  self.assertAlmostEqual(m.roc_auc_score(np.array([0,1]),np.array([.4,.4])),.5)
  p=scores([(0,.4),(3,.7)]);p[1]['observed_until']=4
  with self.assertRaises(ValueError):m.evaluate([gt()],p,.5)
 def test_unknown_time_and_pooled_metrics(self):
  a=gt();a['coverage']='annotated_intervals';a['known_intervals']=[[4,7]]
  b=gt('w','other');b['events']=[];b['label']='normal'
  r=m.evaluate([a,b],scores([(0,1)])+scores([(0,0)],'w'),.5)['pooled']
  self.assertEqual(r['evaluated_frames'],13)
  self.assertEqual(r['frame_ap'],1)
  self.assertEqual(r['frame_auc'],1)
if __name__=='__main__':unittest.main()
