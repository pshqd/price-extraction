"""Классификация фрагментов с признаками из текстовых моделей."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from catboost import CatBoostClassifier


def text_scores(texts, labels, groups):
    # Каждый диалог целиком попадает в одну часть. Словарь строится только на обучении.
    n = len(labels)
    vec = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=5,
                          sublinear_tf=True, max_features=85000)
    train = vec.fit_transform(texts[:n])
    test = vec.transform(texts[n:])
    out = np.zeros(len(texts))
    for fit, held in GroupKFold(n_splits=5).split(train, labels, groups):
        clf = LogisticRegression(C=6, solver='liblinear', tol=0.001, random_state=42)
        clf.fit(train[fit], labels[fit])
        out[held] = clf.decision_function(train[held])
        out[n:] += clf.decision_function(test) / 5
    return out


def predict(data, boundary, seeds=(23, 71, 112)):
    keys, x, context, response, labels = data
    groups = [i for i, _ in keys if i < boundary]
    n = len(groups)
    scores = [text_scores(texts, labels[:n], groups) for texts in (context, response)]
    x = np.column_stack([x, *scores]).astype('float32')
    ensemble = []
    for seed in seeds:
        model = CatBoostClassifier(iterations=400, depth=6, learning_rate=.075,
                                   random_seed=seed, verbose=False, thread_count=5,
                                   allow_writing_files=False)
        model.fit(x[:n], labels[:n])
        ensemble.append(model.predict_proba(x[n:])[:, 1])
    return np.mean(ensemble, axis=0)
