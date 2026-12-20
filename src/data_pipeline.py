from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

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
    # Keep incomplete records: median resists outliers; mode preserves valid categories.
    # Fit both on training rows only to avoid leaking held-out information.
    train, _ = split(df)
    for col, value in [('Biomarker_Level', train.Biomarker_Level.median()),
                       (HIST, train[HIST].mode().iloc[0])]:
        df[col] = df[col].fillna(value)
    if df.isna().any().any() or not df.Patient_ID.is_unique:
        raise ValueError('Missing data or duplicate identifiers')
    return df


def split(df):
    return train_test_split(df, test_size=.2, stratify=df[TARGET], random_state=42)
