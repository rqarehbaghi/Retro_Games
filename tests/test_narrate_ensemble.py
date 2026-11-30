import sys
from pathlib import Path
import unittest
import json
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from narrate_ensemble import validate, narration_schema, evidence_chunks, generate_stage, chunk_prompt


class EnsembleValidationTest(unittest.TestCase):
    def setUp(self):
        self.evidence = {'segments': [{'id': 's1', 'max_words': 4,
                                      'observations': [{'id': 'e1', 'text': 'Health falls'}]}]}

    def test_valid_passage(self):
        script = {'segments': [{'slot': 's1', 'text': 'That leaves less room.', 'evidence_ids': ['e1']}]}
        self.assertEqual(validate(script, self.evidence), script)

    def test_one_extra_word_does_not_discard_grounded_script(self):
        passage = {'slot': 's1', 'text': 'That leaves even less room.', 'evidence_ids': ['e1']}
        script = {'segments': [passage]}
        self.assertEqual(validate(script, self.evidence), script)
        passage['evidence_ids'] = ['invented']
        with self.assertRaisesRegex(ValueError, 'Unsupported evidence'):
            validate(script, self.evidence)

    def test_schema_forbids_extra_outro(self):
        schema = narration_schema(self.evidence)['properties']['segments']
        self.assertEqual(schema['minItems'], 1)
        self.assertEqual(schema['maxItems'], 1)
        self.assertEqual(schema['items']['properties']['slot']['enum'], ['s1'])
        with self.assertRaisesRegex(ValueError, 'No extra outro'):
            validate({'segments': []}, self.evidence)

    def test_shorter_grounded_passage_survives_editorial_length_target(self):
        self.evidence['segments'][0].update(min_words=26, max_words=34)
        script = {'segments': [{'slot': 's1', 'text': 'That leaves less room.', 'evidence_ids': ['e1']}]}
        self.assertEqual(validate(script, self.evidence), script)

    def test_silence_is_explicit_and_limited_to_allowed_windows(self):
        silent = {'segments': [{'slot': 's1', 'text': '', 'evidence_ids': []}]}
        with self.assertRaises(ValueError):
            validate(silent, self.evidence)
        self.evidence['segments'][0]['allow_silence'] = True
        self.assertEqual(validate(silent, self.evidence), silent)
        silent['segments'][0]['evidence_ids'] = ['e1']
        self.assertEqual(validate(silent, self.evidence)['segments'][0]['evidence_ids'], [])


class EnsembleChunkTests(unittest.TestCase):
    def test_failed_batch_recovers_single_slots_without_resume(self):
        evidence = dict(self.evidence, segments=self.evidence['segments'][:3])
        def reply(payload):
            slots = payload['format']['properties']['segments']['items']['properties']['slot']['enum']
            if len(slots) > 1:
                return {'response': 'invalid'}
            slot = slots[0]
            return {'response': json.dumps({'segments': [{'slot': slot, 'text': 'Okay.',
                                                          'evidence_ids': ['e' + slot[1:]]}]})}
        with tempfile.TemporaryDirectory() as directory, patch('narrate_ensemble.generate_response', side_effect=reply):
            result = generate_stage('master', 'model', evidence, [], [], Path(directory), lambda *args: None)
        self.assertEqual([x['slot'] for x in result['segments']], ['s0', 's1', 's2'])

    def setUp(self):
        self.evidence = {'game': 'AnyGame', 'segments': [
            {'id': 's%d' % index, 'max_words': 8, 'min_words': 2,
             'observations': [{'id': 'e%d' % index, 'text': 'Supported event'}]}
            for index in range(21)]}

    def test_long_script_is_partitioned_without_lost_or_duplicate_slots(self):
        chunks = list(evidence_chunks(self.evidence))
        self.assertEqual(len(chunks), 6)
        self.assertTrue(all(len(c['segments']) <= 4 for c in chunks))
        self.assertEqual([s['id'] for c in chunks for s in c['segments']],
                         [s['id'] for s in self.evidence['segments']])

    def test_large_evidence_is_split_before_context_limit(self):
        for slot in self.evidence['segments']:
            slot['observations'][0]['text'] = 'detail ' * 700
        self.assertTrue(all(len(c['segments']) == 1 for c in evidence_chunks(self.evidence)))

    def test_master_gets_only_matching_draft_slots(self):
        chunk = next(evidence_chunks(self.evidence))
        drafts = [{'segments': [{'slot': 's0', 'text': 'current'},
                               {'slot': 's20', 'text': 'future_secret'}]}]
        prompt = chunk_prompt('master', chunk, [], drafts)
        self.assertIn('current', prompt)
        self.assertNotIn('future_secret', prompt)

    def test_generation_is_bounded_and_resume_keeps_completed_chunks(self):
        calls = []
        def reply(payload):
            calls.append(payload)
            slots = payload['format']['properties']['segments']['items']['properties']['slot']['enum']
            return {'response': json.dumps({'segments': [
                {'slot': slot, 'text': 'A supported reaction.', 'evidence_ids': ['e' + slot[1:]]}
                for slot in slots]}), 'done_reason': 'stop'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def save(name, value):
                (root / name).write_text(json.dumps(value), encoding='utf-8')
            with patch('narrate_ensemble.generate_response', side_effect=reply):
                script = generate_stage('draft_a', 'test-model', self.evidence, [],
                                        ['thinking'], root, save)
                resumed = generate_stage('draft_a', 'test-model', self.evidence, [],
                                         ['thinking'], root, save, resume=True)
            self.assertEqual(len(calls), 6)
            self.assertEqual(len(script['segments']), 21)
            self.assertEqual(resumed, script)
            self.assertTrue(all(call['think'] for call in calls))
            self.assertEqual(calls[-1]['keep_alive'], 0)
            self.assertEqual(len(list(root.glob('*_attempt_0.json'))), 6)
