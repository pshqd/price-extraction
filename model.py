"""Классификация фрагментов с признаками из текстовых моделей."""

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from negotiation import extra
from services import signals


def text_scores(texts, labels, groups):
    # Каждый диалог целиком попадает в одну часть. Словарь строится только на обучении.
    n = len(labels)
    vec = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 5), min_df=5, sublinear_tf=True, max_features=85000
    )
    train = vec.fit_transform(texts[:n])
    test = vec.transform(texts[n:])
    out = np.zeros(len(texts))
    for fit, held in GroupKFold(n_splits=5).split(train, labels, groups):
        clf = LogisticRegression(C=6, solver="liblinear", tol=0.001, random_state=42)
        clf.fit(train[fit], labels[fit])
        out[held] = clf.decision_function(train[held])
        out[n:] += clf.decision_function(test) / 5
    return out


def predict(data, boundary, rows):
    """Общая оценка и поправка для услуг. Метки после boundary не участвуют в обучении."""
    keys, x, context, response, labels = data
    groups = [i for i, _ in keys if i < boundary]
    n = len(groups)
    scores = [text_scores(texts, labels[:n], groups) for texts in (context, response)]
    dialogue = np.asarray([f for row in rows for f in extra(row)], dtype=np.float32)
    if len(dialogue) != len(keys):
        raise ValueError("Не совпадает число фрагментов и строк признаков")
    structured = np.column_stack([x, dialogue])
    with_text = np.column_stack([structured, *scores]).astype("float32")
    # В первой модели нет TF-IDF. Она опирается на форму суммы и признаки торга.
    configurations = [
        (structured, 5, 480, 0.065, 4),
        (np.column_stack([x, *scores, dialogue]).astype("float32"), 6, 400, 0.075, 3),
        (with_text, 7, 420, 0.065, 6),
    ]
    predictions = []
    for features, depth, iterations, rate, penalty in configurations:
        model = CatBoostClassifier(
            iterations=iterations,
            depth=depth,
            learning_rate=rate,
            l2_leaf_reg=penalty,
            random_seed=23,
            verbose=False,
            thread_count=5,
            allow_writing_files=False,
        )
        model.fit(features[:n], labels[:n])
        predictions.append(model.predict_proba(features[n:])[:, 1])
    result = np.mean(predictions, axis=0)
    # Маска относится к фрагментам, поэтому в одном чате может быть несколько строк.
    mask = np.array([rows[i]["vertical"] == "Services" for i, _ in keys])
    count = int(mask[:n].sum())
    if mask[n:].any() and len(np.unique(labels[:n][mask[:n]])) == 2:
        service_x = np.asarray(
            [f for row in rows if row["vertical"] == "Services" for f in signals(row)],
            dtype=np.float32,
        )
        if len(service_x) != mask.sum():
            raise ValueError("Потеряны признаки услуг")
        specialist = CatBoostClassifier(
            depth=5,
            iterations=300,
            learning_rate=0.065,
            l2_leaf_reg=4,
            random_seed=31,
            verbose=False,
            thread_count=4,
            allow_writing_files=False,
        )
        specialist.fit(service_x[:count], labels[:n][mask[:n]])
        service_p = specialist.predict_proba(service_x[count:])[:, 1]
        result[mask[n:]] = 0.75 * result[mask[n:]] + 0.25 * service_p
    return result


# Вес нейросети в смеси. Остальной вес приходится на ансамбль CatBoost.
WEIGHTS = {"Goods": 0.35, "Transport": 0.35, "Realty": 0.35, "Services": 0.0}


def blend(base, neural, verticals):
    weights = np.array([WEIGHTS[v] for v in verticals])
    if len(base) != len(neural) or len(base) != len(weights):
        raise ValueError("Разное число оценок для фрагментов")
    return (1 - weights) * base + weights * neural


def ensemble(data, boundary, rows, device, model_dir):
    base = predict(data, boundary, rows)
    if device == "off":
        return base
    from neural import neural_scores

    probs = neural_scores(rows, boundary, data[0], device, model_dir)
    verticals = [rows[i]["vertical"] for i, _ in data[0] if i >= boundary]
    return blend(base, probs, verticals)
