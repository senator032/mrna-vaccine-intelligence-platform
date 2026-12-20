from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt

NUM = ['Age', 'Biomarker_Level', 'Vaccine_Dose_mcg']
HIST = 'Prior_Reaction_History'
TARGET = 'Reaction_Score'
FEATURES = NUM + [HIST, 'Pre_Existing_Conditions']
OUT = Path('outputs')


class MissingColumnError(ValueError):
    pass


def load_and_clean(path):
    # "None" is a legitimate category, not an empty cell.
    df = pd.read_csv(path, keep_default_na=False, na_values=['', 'NA', 'NaN'])
    missing = set(FEATURES + [TARGET, 'Patient_ID']) - set(df)
    if missing:
        raise MissingColumnError(str(sorted(missing)))
    train, _ = split(df)
    for col, value in [('Biomarker_Level', train.Biomarker_Level.median()),
                       (HIST, train[HIST].mode().iloc[0])]:
        df[col] = df[col].fillna(value)
    if df.isna().any().any() or not df.Patient_ID.is_unique:
        raise ValueError('Missing data or duplicate identifiers')
    return df


def split(df):
    return train_test_split(df, test_size=.2, stratify=df[TARGET], random_state=42)


def train():
    (OUT / 'figures').mkdir(parents=True, exist_ok=True)
    df = load_and_clean('data/patient_records.csv')
    df.to_csv('data/patient_records_clean.csv', index=False)
    train_df, test = split(df)
    y = test[TARGET]
    scores = {}
    for name, estimator in [('Logistic', LogisticRegression(max_iter=1000)),
                            ('Forest', RandomForestClassifier(n_estimators=300, random_state=42))]:
        prep = ColumnTransformer([('scale', StandardScaler(), NUM),
                                  ('history', OneHotEncoder(handle_unknown='ignore'), [HIST])],
                                 remainder='passthrough')
        model = make_pipeline(prep, estimator).fit(train_df[FEATURES], train_df[TARGET])
        pred = model.predict(test[FEATURES])
        scores[name] = f1_score(y, pred)
        joblib.dump(model, OUT / f'{name}.joblib')
        (OUT / f'figures/{name}.txt').write_text(classification_report(y, pred, digits=4))
        display = ConfusionMatrixDisplay.from_predictions(y, pred, cmap='Blues')
        display.ax_.set_title(name + ' | held-out records')
        plt.savefig(OUT / f'figures/{name}.png', dpi=180)
        plt.close()
    winner = max(scores, key=scores.get)
    model = joblib.load(OUT / f'{winner}.joblib')
    joblib.dump(model, OUT / 'risk_model.joblib')
    np.savez(OUT / 'roc.npz', y=y, scores=model.predict_proba(test[FEATURES])[:, 1],
             ids=test.Patient_ID.to_numpy(dtype=str), winner=winner)
    print(scores, winner)


if __name__ == '__main__':
    train()
