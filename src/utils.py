import re
import pandas as pd
import numpy as np
from itertools import combinations
from collections import defaultdict
from sklearn.metrics import confusion_matrix, classification_report

def get_open_ngrams(word: str, n: int, include_boundaries: bool = True) -> set:
    """Genera un conjunt d’n-grams oberts (skip-grams) per a una paraula."""
    open_ngrams = {"".join(x) for x in combinations(word, n)}

    if (len(word) < 1) or not include_boundaries:
        return open_ngrams

    if n == 2:
        open_ngrams.add(f"_{word[0]}")
        open_ngrams.add(f"{word[-1]}_")
        return open_ngrams

    suffix_combs = list(combinations(word, n - 1))
    for suffix in suffix_combs:
        if suffix[0] == word[0]:
            open_ngrams.add("_" + "".join(suffix))

    for prefix in suffix_combs:
        if prefix[-1] == word[-1]:
            open_ngrams.add("".join(prefix) + "_")

    return open_ngrams

def extract_open_bigrams_from_mult_texts(texts, n=2, include_boundaries=True):
    X_ngrams = []
    for text in texts:
        text_lower = str(text).lower()
        words = re.findall(r'\b\w+\b', text_lower)
        text_bigrams_set = set()
        for word in words:
            ngrams = get_open_ngrams(word, n, include_boundaries)
            text_bigrams_set.update(ngrams)
        X_ngrams.append(list(text_bigrams_set))
    return X_ngrams

def extract_open_bigrams_from_one_text(text, n=2, include_boundaries=True):
    text_lower = str(text).lower()
    words_in_text = re.findall(r'\b\w+\b', text_lower)
    text_bigrams_set = set()
    for word in words_in_text:
        ngrams = get_open_ngrams(word, n, include_boundaries)
        text_bigrams_set.update(ngrams)
    return list(text_bigrams_set)

def get_confusion_matrix(y_true, y_pred, languages):
    cm = confusion_matrix(y_true, y_pred, labels=languages)
    return pd.DataFrame(cm, index=languages, columns=languages)

def get_top_features_per_language(vectorizer, model, top_k=5):
    feature_names = np.array(vectorizer.get_feature_names_out())
    top_features = {}
    for class_index, language in enumerate(model.classes):
        class_feature_log_probs = model.feature_log_prob_[class_index]
        top_indices = np.argsort(-class_feature_log_probs)[:top_k]
        top_features[language] = feature_names[top_indices].tolist()
    return pd.DataFrame(top_features)