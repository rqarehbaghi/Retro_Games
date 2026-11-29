"""Measured local speech scheduling without loading a voice model."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import tts


class LocalTimingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def wav(self, name, seconds):
        path = self.root / (name + '.wav')
        with wave.open(str(path), 'wb') as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(8000)
            handle.writeframes(b'\x00\x00' * round(seconds * 8000))
        return str(path)

    def test_bounded_passages_and_closing_stay_in_their_own_windows(self):
        first, last = self.wav('first', 6), self.wav('last', 5)
        placed = tts.space_clips([(0.6, first, False, 10),
                                  (20, last, True, 29.6)], 30, verbose=False)
        self.assertEqual(placed, [(0.6, first), (20, last)])

    def test_slow_body_is_refused_instead_of_drifting_into_the_next_scene(self):
        slow = self.wav('slow', 12)
        with self.assertRaisesRegex(ValueError, 'no words were cut'):
            tts.space_clips([(1, slow, False, 10)], 30, verbose=False)

    def test_slow_closing_is_refused_instead_of_disappearing(self):
        slow = self.wav('closing', 12)
        with self.assertRaisesRegex(ValueError, 'Narration closing'):
            tts.space_clips([(20, slow, True, 29.6)], 30, verbose=False)

    def test_deadline_cannot_extend_past_video(self):
        clip = self.wav('line', 2)
        with self.assertRaisesRegex(ValueError, 'inside the footage'):
            tts.space_clips([(20, clip, True, 31)], 30, verbose=False)

    def test_bounded_script_cannot_mix_flowing_lines_or_misplace_the_closing(self):
        clip = self.wav('line', 2)
        with self.assertRaisesRegex(ValueError, 'Do not mix'):
            tts.space_clips([(1, clip, False, 10), (12, clip, True)], 30)
        with self.assertRaisesRegex(ValueError, 'final passage'):
            tts.space_clips([(1, clip, True, 10), (12, clip, False, 20)], 30)

    def test_bounded_windows_cannot_overlap_or_jump_backwards(self):
        clip = self.wav('line', 2)
        with self.assertRaisesRegex(ValueError, 'non-overlapping'):
            tts.space_clips([(12, clip, False, 20), (1, clip, True, 10)], 30)

    def test_breathing_room_is_measured_not_guessed_from_word_count(self):
        clip = self.wav('line', 3)
        with self.assertRaisesRegex(ValueError, 'breathing room'):
            tts.space_clips([(1, clip, False, 4), (4, clip, True, 10)], 12)

    def test_missing_audio_does_not_silently_count_as_zero_seconds(self):
        with self.assertRaises(FileNotFoundError):
            tts.space_clips([(None, str(self.root / 'missing.wav'), False)], 30)

    def test_empty_audio_is_refused(self):
        clip = self.wav('empty', 0)
        with self.assertRaisesRegex(ValueError, 'empty or invalid'):
            tts.space_clips([(1, clip, False)], 30)

    def test_legacy_flow_keeps_anchors_and_reserves_the_closing(self):
        one, two, last = self.wav('one', 2), self.wav('two', 3), self.wav('last', 4)
        placed = tts.space_clips([(None, one, False), (8, two, False),
                                  (15, last, True)], 20, verbose=False)
        self.assertEqual(placed[:2], [(0.6, one), (8, two)])
        self.assertAlmostEqual(placed[-1][0], 15.7)

    def test_legacy_closing_never_moves_before_the_fact_it_names(self):
        clip = self.wav('last', 4)
        with self.assertRaisesRegex(ValueError, 'Closing narration does not fit'):
            tts.space_clips([(18, clip, True)], 20, verbose=False)

    def test_legacy_body_can_be_dropped_to_protect_the_closing(self):
        body, closing = self.wav('body', 19), self.wav('last', 4)
        placed = tts.space_clips([(None, body, False), (None, closing, True)],
                                 20, verbose=False)
        self.assertEqual(len(placed), 1)
        self.assertEqual(placed[0][1], closing)
        self.assertLessEqual(placed[0][0] + 4, 20)

    def test_report_measures_leading_middle_and_trailing_gaps(self):
        first, last = self.wav('first', 3), self.wav('last', 2)
        report = tts.timing_report([(1, first), (80, last)], 100, input_count=3)
        self.assertEqual(report['audio_seconds'], 5)
        self.assertAlmostEqual(report['coverage_fraction'], 0.05)
        self.assertEqual(report['longest_gap_seconds'], 76)
        self.assertEqual([gap['seconds'] for gap in report['gaps']], [1, 76, 18])
        self.assertEqual(report['dropped_passages'], 1)
        self.assertEqual(report['passages'][-1]['end'], 82)

    def test_bounded_build_writes_measured_report_and_warns_when_sparse(self):
        clip = self.wav('last', 2)
        out = self.root / 'narration.wav'
        log = io.StringIO()
        with patch('tts.subprocess.run') as run, contextlib.redirect_stdout(log):
            path, placed = tts.build_track([(80, clip, True, 99)], 100, str(out))
        self.assertEqual(path, str(out))
        self.assertEqual(placed, [(80, clip)])
        report = json.loads(out.with_suffix('.timing.json').read_text())
        self.assertEqual(report['audio_seconds'], 2)
        self.assertEqual(report['longest_gap_seconds'], 80)
        self.assertIn('WARNING: narration is sparse', log.getvalue())
        self.assertEqual(run.call_count, 1)

    def test_synthesis_preserves_a_window_but_keeps_legacy_tuple_shape(self):
        class FakeAudio:
            def squeeze(self):
                return self

        model = SimpleNamespace(sr=8000, generate=lambda *_a, **_k: FakeAudio())
        numpy = SimpleNamespace(asarray=lambda value: value)
        soundfile = SimpleNamespace(write=lambda *_a, **_k: None)
        with patch.dict('sys.modules', {'numpy': numpy, 'soundfile': soundfile}):
            clips = tts.speak_lines([
                {'text': 'An anchored thought.', 'anchor': 1, 'end': 9},
                {'text': 'See you next time.', 'anchor': 12, 'closing': True},
            ], str(self.root), model=model, verbose=False)
        self.assertEqual(clips[0][0::2], (1, False))
        self.assertEqual(clips[0][3], 9)
        self.assertEqual(len(clips[1]), 3)
        self.assertTrue(clips[1][2])


if __name__ == '__main__':
    unittest.main()
