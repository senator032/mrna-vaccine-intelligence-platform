import sys
sys.path.insert(0, 'src')
import unittest
from unittest.mock import Mock
from io import StringIO
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from attention import SEQ, encode_sequence, self_attention
from data_pipeline import FEATURES, OUT, TARGET, MissingColumnError, load_and_clean, split
from report_generator import generate_report, ClinicalSafetyReport, NOTICE


class Tests(unittest.TestCase):
    def test_data(self):
        with self.assertRaisesRegex(MissingColumnError, 'Age'):
            load_and_clean(StringIO('Patient_ID\n1'))
        df = load_and_clean('data/patient_records.csv')
        self.assertFalse(df.isna().any().any())
        train_df, test = split(df)
        model = joblib.load(OUT/'risk_model.joblib')
        x = model[0].transform(train_df[FEATURES])[:, :3]
        np.testing.assert_allclose(x.mean(0), 0, atol=1e-10)
        np.testing.assert_allclose(x.std(0), 1)
        roc = np.load(OUT/'roc.npz')
        np.testing.assert_array_equal(test.Patient_ID, roc['ids'])
        np.testing.assert_allclose(model.predict_proba(test[FEATURES])[:,1], roc['scores'])

    def test_selection_and_reload(self):
        validation = pd.read_csv(OUT/'validation.csv')
        best = validation[validation.qualified].sort_values(['accuracy', 'f1', 'brier'],
                                      ascending=[False, False, True]).iloc[0]
        roc = np.load(OUT/'roc.npz')
        self.assertIn(str(roc['winner']), [best.model, 'Logistic', 'Forest'])
        self.assertAlmostEqual(float(roc['threshold']), best.threshold if str(roc['winner']) == best.model else .5)
        raw = pd.read_csv('data/patient_records.csv', keep_default_na=False, na_values=[''])
        _, test = split(raw)
        model = joblib.load(OUT/'risk_model.joblib')
        np.testing.assert_array_equal(model.predict(test[FEATURES]),
                                      roc['scores'] >= roc['threshold'])
        np.testing.assert_allclose(model.predict_proba(test[FEATURES])[:, 1], roc['scores'])
        self.assertNotIn('Patient_ID', model.feature_names_in_)
        self.assertNotIn(TARGET, model.feature_names_in_)

    def test_attention(self):
        with self.assertRaises(ValueError):
            encode_sequence('ACGX')
        self.assertEqual(encode_sequence('ACGU').shape, (4,8))
        _, w = self_attention(encode_sequence(SEQ))
        self.assertEqual(w.shape, (15,15))
        np.testing.assert_allclose(w.sum(1), 1)

    def test_guardrails(self):
        llm = Mock()
        llm.invoke.return_value = '{}'
        chunks = ['Doses above 100 micrograms require secondary clinician review.']
        with self.assertRaisesRegex(ValueError, 'two attempts'):
            generate_report('higher', .7, chunks, llm)
        self.assertEqual(llm.invoke.call_count, 2)
        llm.invoke.return_value = ClinicalSafetyReport(Eligible_For_Vaccine=True,
            Recommended_Dose_mg=.2, Reasoning_Steps=['test'], FDA_Safety_Warnings_Cited=chunks,
            Disclaimer=NOTICE).model_dump_json()
        for evidence in [chunks, []]:
            result = generate_report('higher', .7, evidence, llm)
            self.assertFalse(result.Eligible_For_Vaccine)
            self.assertEqual(result.Recommended_Dose_mg, 0)

    def test_outputs(self):
        from PIL import Image
        with Image.open(OUT/'figures/dashboard.png') as im:
            self.assertGreaterEqual(im.info['dpi'][0], 150)
            im.verify()
        source = Path('data/mrna_safety_guidelines.txt').read_text(encoding='utf8')
        reports = list((OUT/'reports').glob('*.json'))
        self.assertGreaterEqual(len(reports), 5)
        for path in reports:
            report = ClinicalSafetyReport.model_validate_json(path.read_bytes())
            self.assertIn(NOTICE, path.with_suffix('.md').read_text(encoding='utf8'))
            self.assertTrue(report.FDA_Safety_Warnings_Cited)
            for quote in report.FDA_Safety_Warnings_Cited:
                self.assertIn(quote, source)


if __name__ == '__main__':
    unittest.main()
