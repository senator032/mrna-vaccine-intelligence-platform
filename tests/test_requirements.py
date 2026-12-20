import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, 'src')
import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError
from attention import encode_sequence, self_attention
from data_pipeline import FEATURES, HIST, TARGET, load_and_clean, split
from rag_index import QUESTIONS, build_index, open_index, query_guidelines, answer
from report_generator import generate_report, generation_inputs
from schemas import ClinicalSafetyReport, NOTICE

GUIDE = Path('data/mrna_safety_guidelines.txt').read_text(encoding='utf-8-sig')
CASE = dict(Age=42, Pre_Existing_Conditions=0, Biomarker_Level=2.0,
            Vaccine_Dose_mcg=50.0, Prior_Reaction_History='None')


def valid():
    payload, quotes = generation_inputs('lower', .2, [GUIDE], CASE)
    return dict(Eligible_For_Vaccine=True, Recommended_Dose_mg=.05,
                Reasoning_Steps=payload['model_output']['facts'][:2], FDA_Safety_Warnings_Cited=quotes[:1],
                Disclaimer=NOTICE)


class DataTests(unittest.TestCase):
    def test_imputation_split_and_model_evaluations(self):
        raw = pd.read_csv('data/patient_records.csv', keep_default_na=False, na_values=[''])
        clean = load_and_clean('data/patient_records.csv')
        train, test = split(raw)
        self.assertEqual((len(train),len(test)), (400,100))
        self.assertTrue(set(train.index).isdisjoint(test.index))
        self.assertAlmostEqual(train[TARGET].mean(), test[TARGET].mean())
        for name, fill in [('Biomarker_Level', train.Biomarker_Level.median()),
                           (HIST, train[HIST].mode().iloc[0])]:
            self.assertTrue((clean.loc[raw[name].isna(),name] == fill).all())
        fitted = joblib.load('outputs/risk_model.joblib')
        self.assertEqual(len(fitted.predict(test[FEATURES])), 100)
        for model in ['Logistic','Forest','Optimized']:
            self.assertIn('precision', Path(f'outputs/figures/{model}.txt').read_text())
            self.assertTrue(Path(f'outputs/figures/{model}.png').is_file())

    def test_lengths(self):
        for n in [5,15,50]:
            out, weights = self_attention(encode_sequence('A'*n))
            self.assertEqual(out.shape, (n,8))
            np.testing.assert_allclose(weights, np.full((n,n),1/n))
        for bad in ['', 'A', 'ACGUU1', 'A'*51]:
            with self.assertRaises(ValueError):
                encode_sequence(bad)

    def test_attention_notebook(self):
        namespace = {}
        for cell in json.loads(Path('notebooks/02_attention_math.ipynb').read_text(encoding='utf-8-sig'))['cells']:
            if cell['cell_type'] == 'code':
                exec(''.join(cell['source']).replace('plt.show()', 'plt.close(fig)'), namespace)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = open_index()
        if not cls.store[1].count():
            build_index()
            cls.store = open_index()

    def test_persistence_and_overlap(self):
        encoder, db = self.store
        result = db.get(include=['documents','embeddings'])
        self.assertEqual(len(result['embeddings']), 4)
        docs = sorted(result['documents'], key=GUIDE.index)
        for doc in docs:
            self.assertTrue(300 <= len(encoder.tokenizer.encode(doc, add_special_tokens=False, verbose=False)) <= 500)
        for a,b in zip(docs, docs[1:]):
            shared = GUIDE[GUIDE.index(b):GUIDE.index(a)+len(a)]
            self.assertTrue(45 <= len(encoder.tokenizer.tokenize(shared)) <= 55)

    def test_log_excludes_query_and_source_text(self):
        docs, _ = query_guidelines(self.store, '   ')
        self.assertEqual(docs, [])
        entry = json.loads(Path('outputs/retrieval_metrics.jsonl').read_text().splitlines()[-1])
        self.assertEqual(set(entry), {'seconds', 'matches', 'distances'})
        self.assertEqual(entry['matches'], 0)

    def test_top_matches_and_abstention(self):
        for q, keyword in zip(QUESTIONS, ['30 days','quarantined','pediatric','anaphylaxis','24 hours']):
            docs, elapsed = query_guidelines(self.store, q)
            self.assertEqual(len(docs), 3)
            self.assertIn(keyword, docs[0])
            self.assertTrue(0 < elapsed < 5)
        self.assertEqual(answer(self.store, QUESTIONS[-1]), 'No supporting passage.')
        self.assertIn(answer(self.store, QUESTIONS[3]), GUIDE)
        self.assertEqual(len(query_guidelines(self.store, QUESTIONS[2], 1)[0]), 1)


class ReportTests(unittest.TestCase):
    def test_five_generated_cases(self):
        raw = pd.read_csv('data/patient_records.csv', keep_default_na=False, na_values=['']).set_index('Patient_ID')
        cases = np.load('outputs/roc.npz')['ids'][:5]
        outcomes = set()
        for pid in cases:
            report = ClinicalSafetyReport.model_validate_json(Path(f'outputs/reports/{pid}.json').read_bytes())
            outcomes.add(report.Eligible_For_Vaccine)
            expected = raw.at[pid, 'Vaccine_Dose_mcg']/1000 if report.Eligible_For_Vaccine else 0
            self.assertAlmostEqual(expected, report.Recommended_Dose_mg)
            self.assertIn('probability', report.Reasoning_Steps[0])
        self.assertEqual(outcomes, {True, False})

    def test_schema(self):
        for field in valid():
            obj = valid()
            del obj[field]
            with self.assertRaises(ValidationError):
                ClinicalSafetyReport(**obj)
        for change in [dict(extra=True), dict(Eligible_For_Vaccine='true'), dict(Disclaimer=''),
                       dict(Recommended_Dose_mg='0.05'), dict(Reasoning_Steps=[])]:
            with self.assertRaises(ValidationError):
                ClinicalSafetyReport(**(valid() | change))

    def test_retry_with_raw_json(self):
        llm = Mock()
        llm.invoke.side_effect = ['not json', json.dumps(valid())]
        r = generate_report('lower', .2, [GUIDE], llm, CASE)
        self.assertEqual(llm.invoke.call_count, 2)
        self.assertTrue(r.Eligible_For_Vaccine)
        self.assertEqual(r.Recommended_Dose_mg, .05)

    def test_fabricated_content_rejected(self):
        for key in ['Reasoning_Steps', 'FDA_Safety_Warnings_Cited']:
            llm = Mock()
            llm.invoke.return_value = json.dumps(valid() | {key:['invented claim']})
            with self.assertRaisesRegex(ValueError, 'two attempts'):
                generate_report('lower', .2, [GUIDE], llm, CASE)
            self.assertEqual(llm.invoke.call_count, 2)

    def test_limits_and_abstention(self):
        llm = Mock()
        llm.invoke.return_value = json.dumps(valid())
        for chunks, case in [([],CASE), ([GUIDE+'\nMaximum dose: 40 mcg.'],CASE),
                             ([GUIDE],CASE | {'Age':70,'Pre_Existing_Conditions':2}),
                             ([GUIDE],CASE | {HIST:'Moderate'}), ([GUIDE],CASE | {'Age':8}),
                             ([GUIDE],CASE | {'Vaccine_Dose_mcg':101})]:
            r = generate_report('lower', .2, chunks, llm, case)
            self.assertFalse(r.Eligible_For_Vaccine)
            self.assertEqual(r.Recommended_Dose_mg,0)
        llm.invoke.return_value = json.dumps(valid() | {'Recommended_Dose_mg': 50.0})
        self.assertFalse(generate_report('lower', .2, [GUIDE], llm, CASE).Eligible_For_Vaccine)


if __name__ == '__main__':
    unittest.main()
