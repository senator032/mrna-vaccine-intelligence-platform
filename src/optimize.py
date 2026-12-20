"""Training-only model selection on shared, stratified validation folds."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV


def preprocess(numbers, history, ordered=False):
    encoding = (OrdinalEncoder(categories=[['None', 'Mild', 'Moderate']]) if ordered
                else OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    return ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numbers),
        ('history', make_pipeline(SimpleImputer(strategy='most_frequent'),
                                  encoding), [history])
    ], remainder='passthrough')


def candidates():
    models = {'NB': GaussianNB(), 'LDA': LinearDiscriminantAnalysis(),
              'Forest': RandomForestClassifier(n_estimators=300, random_state=42)}
    for c in [.01, .05, .2, 1, 5, 50]:
        lr = LogisticRegression(C=c, max_iter=1500)
        models['Logistic' if c == 1 else f'LR_{c}'] = lr
        models[f'Interactions_{c}'] = make_pipeline(
            PolynomialFeatures(2, include_bias=False), StandardScaler(), clone(lr))
        models[f'Spline_{c}'] = make_pipeline(
            SplineTransformer(n_knots=4, degree=2, include_bias=False), clone(lr))
    for c in [.5, 2, 8]:
        for gamma in [.02, .15]:
            models[f'SVM_{c}_{gamma}'] = CalibratedClassifierCV(
                SVC(C=c, gamma=gamma), cv=3)
    for depth in [1, 2, 3]:
        for n in [60, 180]:
            models[f'Boost_{depth}_{n}'] = GradientBoostingClassifier(
                n_estimators=n, learning_rate=.05, max_depth=depth,
                min_samples_leaf=10, random_state=42)
    for leaf in [3, 10, 20]:
        for cls in [ExtraTreesClassifier, RandomForestClassifier]:
            models[f'{cls.__name__}_{leaf}'] = cls(
                n_estimators=150, min_samples_leaf=leaf, random_state=42)
    return models


BLENDS = {'LinearMix': ['Logistic', 'NB', 'LDA'],
          'SmoothMix': ['LR_0.2', 'Spline_5', 'SVM_2_0.02', 'ExtraTreesClassifier_10'],
          'Mixed': ['Logistic', 'Boost_1_180', 'RandomForestClassifier_10']}


def select(x, y, numbers, history):
    models = candidates()
    models.update({'Ordered_'+k: clone(v) for k,v in models.items()
                   if k.startswith(('LR_', 'SVM_', 'Logistic', 'Spline_', 'Interactions_'))})
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    predictions = {name: [] for name in models}
    labels = []
    for train, valid in folds.split(x, y):
        matrices = {}
        for ordered in [False, True]:
            transformer = preprocess(numbers, history, ordered)
            matrices[ordered] = (transformer.fit_transform(x.iloc[train]),
                                 transformer.transform(x.iloc[valid]))
        labels.append(y.iloc[valid].to_numpy())
        for name, estimator in models.items():
            a, b = matrices[name.startswith("Ordered_")]
            fitted = clone(estimator).fit(a, y.iloc[train])
            predictions[name].append(fitted.predict_proba(b)[:, 1])
    for name, members in BLENDS.items():
        predictions[name] = np.mean([predictions[m] for m in members], axis=0)
        models[name] = VotingClassifier([(m, models[m]) for m in members], voting='soft')
    truth = np.array(labels).astype(bool)
    rows = []
    for name, probs in predictions.items():
        for threshold in [.4, .425, .45, .475, .5, .525, .55, .575, .6]:
            pred = np.array(probs) >= threshold
            acc = (pred == truth).mean(axis=1)
            tp = (truth & pred).sum(axis=1)
            f1 = 2*tp / (truth.sum(axis=1)+pred.sum(axis=1))
            rows.append((name, threshold, round(acc.mean(), 8), f1.mean(), acc.std(),
                         np.mean((np.array(probs)-truth)**2)))
    table = pd.DataFrame(rows, columns=['model','threshold','accuracy','f1','fold_sd','brier'])
    table = table.sort_values(['accuracy','f1','brier'], ascending=[False,False,True])
    baseline = table.query("model == 'Logistic' and threshold == 0.5").iloc[0]
    # Reports use probabilities; do not trade their quality or F1 for accuracy.
    table['qualified'] = (table.brier <= baseline.brier) & (table.f1 >= baseline.f1)
    best = table[table.qualified].iloc[0]
    return models, best, table


if __name__ == '__main__':
    from data_pipeline import split, FEATURES, NUM, HIST, TARGET
    train, _ = split(pd.read_csv('data/patient_records.csv', keep_default_na=False, na_values=['']))
    _, best, scores = select(train[FEATURES], train[TARGET], NUM, HIST)
    scores.to_csv('outputs/validation.csv', index=False)
    print(scores.drop_duplicates('model').head(10))
    print(scores.query("model == 'Logistic' and threshold == .5"))
