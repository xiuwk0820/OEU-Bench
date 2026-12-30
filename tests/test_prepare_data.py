import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('prepare_data', Path(__file__).resolve().parents[1] / 'tools/prepare_data.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class PrepareTests(unittest.TestCase):
    def test_relative_layout_and_flat_download(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = root / 'nested' / 'video.mp4'
            video.parent.mkdir(); video.write_bytes(b'fixture')
            row = {'dataset':'ucf_crime','source_filename':'video.mp4','source_relative_path':'nested/video.mp4','source_size':7}
            self.assertEqual(module.VideoResolver({'ucf_crime':root}).resolve(row), video.resolve())
            row['source_relative_path'] = 'original/other/video.mp4'
            self.assertEqual(module.VideoResolver({'ucf_crime':root}).resolve(row), video.resolve())

    def test_ambiguous_filename_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ['a','b']:
                (root/name).mkdir(); (root/name/'video.mp4').write_bytes(b'fixture')
            row = {'dataset':'ASHEN','source_filename':'video.mp4','source_relative_path':'absent/video.mp4','source_size':7}
            with self.assertRaisesRegex(ValueError,'Multiple matching'):
                module.VideoResolver({'ASHEN':root}).resolve(row)

    def test_checksum_and_unknown_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row={'video_id':'cue:x','dataset':'CueBench','source_relative_path':'x.mp4','duration':10,'fps':1,'events':[{'start':4,'end':6}],'known_intervals':[[4,6]]}
            data=(json.dumps(row)+'\n').encode()
            (root/'test.jsonl').write_bytes(data)
            (root/'manifest.json').write_text(json.dumps({'files':{'test.jsonl':{'records':1,'sha256':hashlib.sha256(data).hexdigest()}}}))
            self.assertEqual(module.load_records(root,'test')[0]['known_intervals'],[[4,6]])
            (root/'test.jsonl').write_bytes(data+b' ')
            with self.assertRaisesRegex(ValueError,'checksum'):
                module.load_records(root,'test')

if __name__ == '__main__': unittest.main()
