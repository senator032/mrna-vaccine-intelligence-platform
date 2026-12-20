import json
import os
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, 'src')
from evidence import assess
from provider import openai_generator
from report_generator import generate_report, SYSTEM_PROMPT
from tests.test_requirements import CASE, GUIDE, valid


class EvidenceTests(unittest.TestCase):
    def test_equivalent_limits(self):
        for phrase in ['Maximum safe dose is 0.04 mg.', 'Do not exceed 40 micrograms.',
                       'Upper limit: 40 µg.', 'No more than 40 ug.', 'Dose < 50 mcg.',
                       'Per dose ceiling of 40 μg.', 'Maximum dose: 20 mg per kg.']:
            with self.subTest(phrase=phrase):
                result = assess('lower', [GUIDE, phrase], CASE)
                self.assertFalse(result.allowed)
                self.assertIn(phrase, result.citations)

    def test_applicability_and_contradictions(self):
        self.assertTrue(assess('lower', [GUIDE, 'Ages 65 and older: maximum dose 40 mcg.'], CASE).allowed)
        self.assertFalse(assess('lower', [GUIDE, 'Ages 18-64: maximum dose 40 mcg.'], CASE).allowed)
        self.assertTrue(assess('lower', [GUIDE, 'At most 0.05 mg.'], CASE).allowed)
        self.assertFalse(assess('lower', [GUIDE, 'At most 0.05 mg.', 'Cap of 30 mcg.'], CASE).allowed)
        self.assertFalse(assess('lower', [GUIDE, 'Maximum dose: unknown.'], CASE).allowed)

    def test_prompt_has_no_verdict_or_label(self):
        llm = Mock()
        llm.invoke.return_value = json.dumps(valid())
        generate_report('lower', .2, [GUIDE], llm, CASE | {'Patient_ID':'PRIVATE','Reaction_Score':1})
        request = llm.invoke.call_args.args[0]
        payload = json.loads(request['prompt'])
        self.assertEqual(set(payload), {'model_output','retrieved_excerpts'})
        self.assertTrue(payload['retrieved_excerpts'])
        self.assertTrue(all(q in GUIDE for q in payload['retrieved_excerpts']))
        for forbidden in ['PRIVATE','Reaction_Score','simulation_check','Eligible_For_Vaccine']:
            self.assertNotIn(forbidden, request['prompt'])
        self.assertIn('true', request['grammar'])
        self.assertIn('false', request['grammar'])

    def test_unrecognized_or_ambiguous_units(self):
        for phrase in ['Maximum dose 0.1 mg/ml.', 'Maximum dose 1/2 mg.',
                       'Maximum dose 1e-3 mg.', 'Upper limit: 0.2 or 0.4 mg per kg.']:
            with self.subTest(phrase=phrase):
                self.assertFalse(assess('lower', [GUIDE, phrase], CASE).allowed)

    def test_model_can_defer(self):
        llm = Mock()
        llm.invoke.return_value = json.dumps(valid() | dict(Eligible_For_Vaccine=False, Recommended_Dose_mg=0.0))
        report = generate_report('lower', .2, [GUIDE], llm, CASE)
        self.assertFalse(report.Eligible_For_Vaccine)
        self.assertIn('abstained',report.Reasoning_Steps[-1])

    @patch.dict(os.environ, {'OPENAI_API_KEY':'mock-only'})
    @patch('provider.httpx.post')
    def test_remote_contract(self, post):
        post.return_value.json.return_value = {'choices':[{'message':{'content':json.dumps(valid())}}]}
        llm = openai_generator(SYSTEM_PROMPT)
        report = generate_report('lower', .2, [GUIDE], llm, CASE)
        self.assertTrue(report.Eligible_For_Vaccine)
        args = post.call_args.kwargs
        self.assertFalse(args['json']['store'])
        self.assertNotIn('mock-only',str(args['json']))
        self.assertEqual(args['json']['messages'][0]['content'], SYSTEM_PROMPT)
        self.assertNotIn('grammar',args['json'])

    @patch.dict(os.environ, {'OPENAI_API_KEY':''})
    def test_missing_key(self):
        with self.assertRaisesRegex(RuntimeError,'OPENAI_API_KEY'):
            openai_generator(SYSTEM_PROMPT)
