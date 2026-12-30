import unittest
from tools.build_metadata import build_record, cue_ranges, frame_pairs


class TestLocalBuild(unittest.TestCase):
    def test_frame_pairs(self):
        self.assertEqual(frame_pairs('x.mp4 Action 2 6 -1 -1', True), {'x': [(2, 6)]})
        self.assertEqual(frame_pairs('x 2 6 9 12', False), {'x': [(2, 6), (9, 12)]})
        with self.assertRaises(ValueError):
            frame_pairs('x 2 6 9', False)

    def test_partial_coverage(self):
        a = [{'timestamp': '00:01-00:03, 00:05-00:07', 'anomaly': True},
             {'timestamp': '00:07-00:08', 'anomaly': False}]
        self.assertEqual(cue_ranges(a, 10), ([[1, 3], [5, 7]], [[1, 3], [5, 8]]))
        with self.assertRaises(ValueError):
            cue_ranges(a + [{'timestamp': '00:02-00:04', 'anomaly': False}], 10)

    def test_ucf_end_clip(self):
        row = dict(dataset='ucf_crime', source_filename='v.mp4', source_relative_path='v.mp4',
                   video_id='v', split='test', source_split='test', source_size=12,
                   fps=10., frame_count=40, duration=4.)
        out = build_record(row, {'ucf_crime': {'v': [(10, 41)]}}, {})
        self.assertEqual(out['events'], [{'start': 1., 'end': 4.}])
        self.assertEqual(out['conversion_notes'], 'endpoint_clipped_to_metadata_frame_count')
        with self.assertRaises(ValueError):
            build_record(row, {'ucf_crime': {}}, {})
