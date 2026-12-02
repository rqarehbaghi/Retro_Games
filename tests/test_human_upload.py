import unittest
from unittest.mock import patch
import writer


class HumanUploadTests(unittest.TestCase):
    def test_retry_checks_first_person_length_and_removes_unrelated_tags(self):
        valid = dict(title='My beach run | TMNT III', description='I play the beach episode. ' * 110,
                     tiktok='I picked Leo.', instagram='My turn on the boardwalk.', twitch='My full run.', tags=['nintendogs'])
        invalid = dict(valid, description='A human player beat a bot.')
        with patch.object(writer, 'write', side_effect=[invalid, valid]) as generate:
            result = writer.copy('TMNT III', '', 357, 1, [(2, 'death', 'NEGATIVE_LIVES')],
                                 60, human_session=True, scene_notes=['A beach'])
        self.assertEqual(generate.call_count, 2)
        prompt = generate.call_args.args[0]
        self.assertNotIn('A beach', prompt)
        self.assertIn('retro fans', prompt)
        self.assertIn('Twitch', prompt)
        self.assertNotIn('NEGATIVE_LIVES', prompt)
        self.assertNotIn('nintendogs', result['tags'])
        self.assertIn('TMNT III', result['title'])
