import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from .utils import (
    extract_open_bigrams_from_mult_texts, 
    extract_open_bigrams_from_one_text
)

class CustomMultinomialNB:
    def __init__(self, alpha = 1.0):
        self.alpha = alpha
        self.class_log_prior_ = None # The log probability of each language
        self.feature_log_prob_ = None # The log probability of each bigram per language
        self.classes = None
        self.n_features_ = None


    def MultinomialNBfit(self, X, y):
        """
        Entrena el classificador Naive Bayes.

        Args:
            X (sparse matrix): Matriu de característiques (e.g., TF-IDF) d'entrenament.
            y (array-like): Etiquetes de classe per a cada mostra.
        """
        y = np.array(y)
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        n_samples, self.n_features_ = X.shape

        self.class_log_prior_ = np.zeros(n_classes)
        self.feature_log_prob_ = np.zeros((n_classes, self.n_features_))

        for index, c in enumerate(self.classes):
            # Quants docs son de la classe buscada?
            c_count = np.sum(y == c)

            # Log de la probabilitat calculada per la classe c
            self.class_log_prior_[index] = np.log(c_count / n_samples)

            # Filtrem per quedarnos amb files de X de la classe c
            X_c = X[y == c]

            # Cada columna de X_c és un bigrama, sumem per columnes per
            # aconseguir cada bigrama per a un idioma/classe
            feature_sum_c = np.array(X_c.sum(axis = 0)).flatten()

            # Numerador: suma de la paraula + alpha
            numerator = feature_sum_c + self.alpha

            # Denominador: suma total de pesos de la classe + (alpha * vocabulari (V))
            denominator = np.sum(feature_sum_c) + (self.alpha * self.n_features_)

            # Per cada bigrama, calculem P(w_i|c) i fem el logaritme
            self.feature_log_prob_[index, :] = np.log(numerator / denominator)

        return self

    def predict_log_proba(self, X):
        # Calculem el producte escalar entre X i els pesos apresos.
        # Com que X té forma (n_samples, n_features) i feature_log_prob_
        # té forma (n_classes, n_features), hem de transposar feature_log_prob_

        joint_log_likelihood = X @ self.feature_log_prob_.T

        # Sumem  el log de P(c) a cada fila
        joint_log_likelihood += self.class_log_prior_

        return joint_log_likelihood


    def MultinomialNBpredict(self, X, y):
        """
        Aplica el classificador Naive Bayes.

        Args:
            X (sparse matrix): Matriu de característiques (e.g., TF-IDF) de test.
            y (array-like): Etiquetes de classe per a cada mostra del test.
        """
        # Obtenim les probabilitats
        log_probs = self.predict_log_proba(X)

        # Busquem l'index de la columna amb el valor més alt per cada fila
        indexes = np.argmax(log_probs, axis = 1)

        # Mapejem index - etiqueta
        y_pred = self.classes[indexes]

        return accuracy_score(y, y_pred), y_pred

    def predict(self, X):
        # Obtenim les probabilitats
        log_probs = self.predict_log_proba(X)

        # Busquem l'index de la columna amb el valor més alt per cada fila
        indexes = np.argmax(log_probs, axis = 1)

        # Mapejem index - etiqueta
        y_pred = self.classes[indexes]

        return y_pred
    
def train_model_from_scratch(path, n=2, test_size=0.2, random_state=42):
    df = pd.read_csv(path)
    texts, labels = df['Text'].tolist(), df['language'].tolist()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state
    )

    X_train_ngrams = extract_open_bigrams_from_mult_texts(X_train_raw, n)
    X_test_ngrams = extract_open_bigrams_from_mult_texts(X_test_raw, n)

    vectorizer = TfidfVectorizer(analyzer=lambda x: x)
    X_train_tfidf = vectorizer.fit_transform(X_train_ngrams)
    X_test_tfidf = vectorizer.transform(X_test_ngrams)

    model = CustomMultinomialNB(alpha=1.0)
    model.MultinomialNBfit(X_train_tfidf, y_train)

    return model, vectorizer, X_train_tfidf, X_test_tfidf, np.array(y_train), np.array(y_test)

def predict_language(text, n, model, vectorizer):
    ngrams = extract_open_bigrams_from_one_text(text, n)
    X = vectorizer.transform([ngrams])
    return model.predict(X)[0]

def explain_prediction(text, n, vectorizer, model, top_k=5):
    ngrams = extract_open_bigrams_from_one_text(text, n)
    vocabulary = vectorizer.vocabulary_
    ngmas_known = [ngram for ngram in ngrams if ngram in vocabulary]
    
    if not ngmas_known:
        return "No hi ha n-grams coneguts."

    X = vectorizer.transform([ngmas_known])
    log_probs = model.predict_log_proba(X)
    predicted_index = np.argmax(log_probs, axis=1)[0]
    
    contributions = []
    for ngram in ngmas_known:
        idx = vocabulary[ngram]
        # El pes és el log_prob multiplicat pel valor TF-IDF (si n'hi ha)
        weight = model.feature_log_prob_[predicted_index, idx]
        contributions.append((ngram, weight))

    contributions.sort(key=lambda x: x[1], reverse=True)
    return {
        'predicted_language': model.classes[predicted_index],
        'top_contributions': contributions[:top_k]
    }