from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, f1_score
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import make_pipeline

import matplotlib.pyplot as plt
from optimize import preprocess, select

from data_pipeline import FEATURES, HIST, NUM, OUT, TARGET, load_and_clean, split, MissingColumnError

def train():
    (OUT / 'figures').mkdir(parents=True, exist_ok=True)
    path = 'data/patient_records.csv'
    load_and_clean(path).to_csv('data/patient_records_clean.csv', index=False)
    # Start with raw missing values: no validation row contributes to imputation.
    train_df, test = split(pd.read_csv(path, keep_default_na=False, na_values=['', 'NA', 'NaN']))
    models, best, scores = select(train_df[FEATURES], train_df[TARGET], NUM, HIST)
    scores.to_csv(OUT/'validation.csv', index=False)
    print(scores.drop_duplicates('model').head())
    y = test[TARGET]
    results = {}
    for name in ['Logistic', 'Forest', 'Optimized']:
        key = best.model if name == 'Optimized' else name
        estimator = models[key]
        if name == 'Optimized':
            estimator = FixedThresholdClassifier(estimator, threshold=float(best.threshold),
                                                  response_method='predict_proba')
        model = make_pipeline(preprocess(NUM, HIST, key.startswith('Ordered_')), estimator)
        model.fit(train_df[FEATURES], train_df[TARGET])
        pred = model.predict(test[FEATURES])
        print(name, 'accuracy', (pred == y).mean(), 'F1', f1_score(y, pred))
        joblib.dump(model, OUT / f'{name}.joblib')
        (OUT / f'figures/{name}.txt').write_text(classification_report(y, pred, digits=4))
        display = ConfusionMatrixDisplay.from_predictions(y, pred, cmap='Blues')
        display.ax_.set_title(key + ' | held-out records')
        plt.savefig(OUT / f'figures/{name}.png', dpi=180)
        plt.close()
        results[name] = (f1_score(y, pred), (pred == y).mean(), model, key)
    # Preserve the course rubric: only promote a challenger with better F1
    # and no loss in accuracy on the original benchmark.
    selected = max(['Logistic', 'Forest'], key=lambda n: results[n][:2])
    if results['Optimized'][0] > results[selected][0] and results['Optimized'][1] >= results[selected][1]:
        selected = 'Optimized'
    _, _, model, key = results[selected]
    print('Selected:', key)
    joblib.dump(model, OUT / 'risk_model.joblib')
    np.savez(OUT / 'roc.npz', y=y, scores=model.predict_proba(test[FEATURES])[:, 1],
                     ids=test.Patient_ID.to_numpy(dtype=str), winner=key, threshold=best.threshold if selected == 'Optimized' else .5)


if __name__ == '__main__':
    train()
