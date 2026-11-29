import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import wave

from overlays import brand_video, branding_intro_point


class BrandingTimingTests(unittest.TestCase):
    def test_opening_gameplay_and_measured_speech_boundary(self):
        self.assertEqual(branding_intro_point(30), 6)
        speech = [{'start': .6, 'spoken_end': 7.1},
                  {'start': 7.15, 'spoken_end': 9.1}]
        self.assertAlmostEqual(branding_intro_point(30, speech=speech, fps=10), 9.2)

    def test_short_or_continuously_spoken_video_skips_intro(self):
        self.assertIsNone(branding_intro_point(5))
        self.assertIsNone(branding_intro_point(10, speech=[{'start': 0, 'spoken_end': 9.5}]))

    def test_bad_timing_is_not_silently_used(self):
        for requested in (-1, float('nan')):
            with self.assertRaises(ValueError):
                branding_intro_point(20, requested=requested)
        with self.assertRaises(ValueError):
            branding_intro_point(20, speech=[{'start': 8, 'spoken_end': 7}])

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
    def test_real_render_preserves_gameplay_and_orders_bumpers_in_both_aspects(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, seconds in [('intro', .4), ('outro', .6)]:
                with wave.open(str(folder / (name + '.wav')), 'wb') as audio:
                    audio.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
                    audio.writeframes(b'\0\0' * int(seconds * 48000))
            for width, height, with_audio in [(320, 180, True), (180, 320, False)]:
                source = folder / f'source_{width}.mp4'
                output = folder / f'branded_{width}.mp4'
                command = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi',
                           '-i', f'color=c=blue:s={width}x{height}:r=10:d=3']
                if with_audio:
                    command += ['-f', 'lavfi', '-i', 'sine=frequency=440:duration=3']
                subprocess.run(command + ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(source)], check=True)
                config = dict(logo=str(root / 'assets/branding/RetroNESTV/Main_Logo.png'),
                              intro=str(folder / 'intro.wav'), outro=str(folder / 'outro.wav'),
                              hook_seconds=.6)
                result = brand_video(str(source), str(output), config,
                                     speech=[{'start': .1, 'spoken_end': .85}])
                self.assertEqual(result['intro_at_source_seconds'], 1.0)
                self.assertIsNone(result['gameplay_offset_seconds'])
                gameplay = [s for s in result['timeline'] if s['kind'] == 'gameplay']
                self.assertEqual([(s['source_start'], s['source_end']) for s in gameplay], [(0, 1), (1, 3)])
                info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams',
                                                          '-show_format', '-of', 'json', str(output)]))
                self.assertAlmostEqual(float(info['format']['duration']), 4.0, delta=.15)
                self.assertTrue(any(s['codec_type'] == 'audio' for s in info['streams']))
                # Inspect actual decoded frames: gameplay first and after the
                # inserted bumper; the bumper must visibly differ from blue.
                def center(at):
                    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', str(at), '-i', str(output),
                        '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
                    offset = ((height // 2) * width + width // 2) * 3
                    return tuple(raw[offset:offset + 3])
                for at in (.2, 1.7, 3.2):
                    red, green, blue = center(at)
                    self.assertLess(red, 40)
                    self.assertLess(green, 40)
                    self.assertGreater(blue, 200)
                self.assertNotEqual(center(1.2), center(.2))
                self.assertNotEqual(center(3.7), center(.2))
                # Same source also exercises the no-safe-gap/outro-only branch.
                config['hook_seconds'] = 6
                skipped = brand_video(str(source), str(output), config)
                self.assertEqual(skipped['intro_seconds'], 0)
                self.assertEqual([s['kind'] for s in skipped['timeline']], ['gameplay', 'outro'])


if __name__ == '__main__':
    unittest.main()
