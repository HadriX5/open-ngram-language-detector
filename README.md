# Open n-gram Language Detector

A high-performance Language Identification (LI) system built from scratch using a custom **Multinomial Naive Bayes** classifier and **Open n-grams** (skip-grams) for robust feature extraction.

## 📖 Overview

This project implements a supervised learning pipeline to detect the language of a given text. Unlike standard n-gram models, this implementation utilizes **Open n-grams**, which allow for non-consecutive character combinations, capturing deeper morphological patterns in different languages.

### Key Features

- **Custom Multinomial Naive Bayes**: Built entirely with `NumPy` to handle high-dimensional sparse data.
- **Open n-gram Tokenization**: Specialized logic to handle word boundaries (`_word_`) and internal character combinations.
- **TF-IDF Vectorization**: Integrated with `scikit-learn` for optimal feature weighting.
- **Model Explainability**: Tools to extract the most influential n-grams per language based on log-probabilities.
- **Performance Analytics**: Built-in support for Confusion Matrices and Classification Reports.

## 🛠️ Installation

1. **Clone the repository**:
    ```bash
    git clone [https://github.com/your-username/open-ngram-detector.git](https://github.com/your-username/open-ngram-detector.git)
    cd open-ngram-detector
    ```
2. **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🚀 Usage

The project is structured as a Python package. You can use the provided main.py as a starting point:

```python
from src import train_model_from_scratch, predict_language, explain_prediction

# 1. Train the model
model, vectorizer, _, _, _, _ = train_model_from_scratch('data/dataset.csv', n=2)
# 2. Predict a new sentence
text = "Aquest és un exemple de text en català."
prediction = predict_language(text, n=2, model=model, vectorizer=vectorizer)
print(f"Predicted Language: {prediction}")
# 3. Explain the decision
explanation = explain_prediction(text, n=2, vectorizer=vectorizer, model=model)
print(explanation['top_contributions'])
```

## 🧠 How it Works

1.  **Open n-gram Extraction**:
    Instead of just taking "cat" -> ['ca', 'at'], the open n-gram approach (with n=2) generates combinations including boundaries:

    Input: cat

    Output: {_c, ca, ct, at, t_}

2.  **The Classifier**:
    The model implements the Multinomial Naive Bayes algorithm. It calculates the posterior probability of a language $L$ given a set of features (n-grams) $F$:

    $$
    P(L | F) \propto P(L) \prod^{n}_{i = 1} P(f_i | L)
    $$

    To handle n-grams not seen during training, we apply Laplace Smoothing ($\alpha$=1.0):

    $$
    P(f_i | L) = \frac{count(f_i, L) + \alpha}{\sum count(f, L) + \alpha + |V|}
    $$

## 📂 Project Structure

```plaintext
├── data/               # CSV datasets (Text, language)
├── src/                # Source code package
│   ├── __init__.py     # Package exports
│   ├── model.py        # ML Model and training logic
│   └── utils.py        # N-gram logic and metrics
├── main.py             # Entry point / Demo script
├── requirements.txt    # Project dependencies
└── README.md           # Documentation
```

## 📊 Evaluation

You can generate a confusion matrix to see which languages are morphologically similar (e.g., Spanish vs. Italian):
| | ca | es | en |
|----|----|----|----|
| ca | 98 | 2 | 0 |
| es | 3 | 95 | 2 |
| en | 0 | 1 | 99 |

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.
