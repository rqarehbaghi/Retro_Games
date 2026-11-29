"""Pure narration planning checks; no emulator, model server, TTS or GPU."""
import ast
import json
from pathlib import Path
import unittest


tree = ast.parse((Path(__file__).resolve().parents[1] / 'studio.py').read_text(encoding='utf-8'))
helpers = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
    and node.name in ('make_ensemble_evidence', 'ensemble_narration_lines', 'narration_attribution')],
    type_ignores=[])
scope = {'json': json}
exec(compile(helpers, 'studio.py', 'exec'), scope)
plan = scope['make_ensemble_evidence']


class NarrationPlanningTests(unittest.TestCase):
    def test_six_minute_game_gets_windows_throughout_with_real_word_budgets(self):
        events = [(second * 60, 'progress', 'Verified progress') for second in range(5, 387, 5)]
        evidence = plan('AnyGame', 1, events, 60, 386.9)
        slots = evidence['segments']
        self.assertEqual(len(slots), 20)
        self.assertAlmostEqual(slots[-1]['end'], 386.5)
        self.assertTrue(all(0 < s['end'] - s['start'] <= 20 for s in slots))
        self.assertTrue(all(b['start'] - a['start'] <= 20.01 for a, b in zip(slots, slots[1:])))
        self.assertGreater(sum(s['min_words'] for s in slots), 450)
        self.assertTrue(all(s['min_words'] <= s['max_words'] for s in slots))

    def test_each_window_sees_only_facts_already_available_at_its_start(self):
        events = [(600, 'hit', 'EARLIER'), (3000, 'clear', 'FUTURE')]
        evidence = plan('AnyGame', 1, events, 60, 80)
        for slot in evidence['segments']:
            for observation in slot['observations']:
                for event in observation['events']:
                    self.assertLessEqual(event['seconds'], slot['start'])
            if slot['start'] < 50:
                self.assertNotIn('FUTURE', json.dumps(slot))

    def test_no_evidence_allows_silence_instead_of_forced_filler(self):
        slots = plan('AnyGame', 1, [], 60, 386.9)['segments']
        self.assertTrue(all(s['allow_silence'] and s['min_words'] == 0 for s in slots[1:-1]))
        self.assertFalse(slots[0]['allow_silence'])
        self.assertFalse(slots[-1]['allow_silence'])

    def test_raw_ambiguous_counter_changes_do_not_force_spoken_claims(self):
        integration = {'events': [{'seconds': 10, 'changes': {
            'unknown_counter': {'before': 0, 'after': 1}}}]}
        slots = plan('AnyGame', 1, [], 60, 60, integration=integration)['segments']
        containing = next(s for s in slots if s['observations'][0]['events'])
        self.assertTrue(containing['allow_silence'])

    def test_short_clip_has_valid_opening_and_closing_deadlines(self):
        slots = plan('AnyGame', 1, [], 60, 15)['segments']
        self.assertEqual([s['purpose'] for s in slots], ['opening', 'closing'])
        self.assertLess(slots[0]['end'], slots[1]['start'])
        self.assertTrue(all(s['start'] < s['end'] <= 15 for s in slots))
        with self.assertRaisesRegex(ValueError, 'at least 15'):
            plan('AnyGame', 1, [], 60, 14.9)

    def test_adapter_skips_silence_protects_final_and_credits_actual_models(self):
        evidence = plan('AnyGame', 1, [], 60, 80)
        script = {'segments': [{'slot': s['id'], 'text': '' if s['allow_silence'] else 'Come along for the next part of this game.'}
                               for s in evidence['segments']]}
        manifest = {'order': ['draft-model-a', 'draft-model-b', 'master-model'],
                    'generation': {'seed': 42}}
        lines = scope['ensemble_narration_lines'](script, evidence, manifest)
        self.assertEqual(len(lines), 2)
        self.assertFalse(lines[0]['closing'])
        self.assertTrue(lines[-1]['closing'])
        self.assertEqual(lines[-1]['end'], evidence['segments'][-1]['end'])
        credit = scope['narration_attribution'](lines, 'unrelated-copy-writer', 999, ensemble=True)
        self.assertIn('draft-model-a -> draft-model-b -> master-model', credit)
        self.assertIn('seed 42', credit)
        self.assertNotIn('999', credit)
        self.assertNotIn('unrelated-copy-writer', credit)


if __name__ == '__main__':
    unittest.main()
