import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools.analyze_gameplay import main, validate


class VisualEvidenceTest(unittest.TestCase):
    def test_truncated_window_does_not_discard_later_windows_and_can_resume(self):
        valid = {'message': {'content': '{"observations":[],"uncertainties":[]}'}}
        replies = iter([{'done_reason': 'length'}, {'done_reason': 'length'}, valid, valid])

        def api(endpoint, payload):
            if endpoint == '/api/chat':
                return next(replies)
            if endpoint == '/api/show':
                return {'capabilities': ['vision']}
            return {'models': [{'name': 'gemma4:12b', 'digest': 'test'}]}

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            video = folder / 'game.mp4'
            video.touch()
            output = folder / 'results'
            argv = ['analyze', '--game', 'test', '--video', str(video), '--player-context', 'solo',
                    '--out-dir', str(output), '--window-cache', str(folder / 'cache')]
            probe = '{"format":{"duration":"10"},"streams":[{"codec_type":"video"}]}'
            with patch('sys.argv', argv), patch('tools.analyze_gameplay.api', side_effect=api), \
                 patch('subprocess.check_output', return_value=probe), \
                 patch('subprocess.run', side_effect=lambda args, **kw: Path(args[-1]).touch()):
                main()
                evidence = json.loads((output / 'evidence.json').read_text())
                self.assertFalse(evidence['complete'])
                self.assertEqual(evidence['skipped_indices'], [0])
                self.assertEqual(len(evidence['windows']), 2)
                main()
                self.assertTrue(json.loads((output / 'evidence.json').read_text())['complete'])

    def test_frame_times_come_from_capture_not_model(self):
        value = validate({'observations': [{'frame_indices': [0, 2],
            'description': 'The displayed number changes.', 'confidence': 'medium'}],
            'uncertainties': ['Digits are small.']}, [1, 2, 3])
        self.assertEqual(value['observations'][0]['sample_times_seconds'], [1, 3])

    def test_invalid_frame_reference_rejected(self):
        with self.assertRaises(ValueError):
            validate({'observations': [{'frame_indices': [5], 'description': 'x',
                'confidence': 'high'}], 'uncertainties': []}, [1, 2, 3])
