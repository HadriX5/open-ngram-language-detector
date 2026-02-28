from src.model import train_model_from_scratch, predict_language, explain_prediction
from src.utils import get_confusion_matrix, get_top_features_per_language

def main():
    DATASET_PATH = 'data/dataset.csv'
    N_GRAM_SIZE = 2
    
    print("--- Initializing the Language Detector ---")

    print(f"Training the model with n-grams of size {N_GRAM_SIZE}...")
    model, vectorizer, X_train, X_test, y_train, y_test = train_model_from_scratch(
        path=DATASET_PATH, 
        n=N_GRAM_SIZE
    )

    accuracy, _ = model.MultinomialNBpredict(X_test, y_test)
    print(f"Model trained successfully. Accuracy on test set: {accuracy:.2%}")

    print("\nGenerating confusion matrix...")
    y_pred = model.predict(X_test)
    cm_df = get_confusion_matrix(y_test, y_pred, model.classes)
    print(cm_df)

    print("\nTop 5 n-grams more representative per language:")
    top_features = get_top_features_per_language(vectorizer, model, top_k=5)
    print(top_features)

    test_text = "This is a simple text to test the model, it can be changed at main.py, line 29."
    print(f"\n--- Analyzing text: '{test_text}' ---")
    
    idioma_predit = predict_language(test_text, n=N_GRAM_SIZE, model=model, vectorizer=vectorizer)
    explicacio = explain_prediction(test_text, n=N_GRAM_SIZE, vectorizer=vectorizer, model=model)
    
    print(f"Detected language: {idioma_predit}")
    print("Top n-grams that decided the result (highest log weight):")
    for ngram, pes in explicacio['top_contributions']:
        print(f"  - '{ngram}': {pes:.4f}")

if __name__ == "__main__":
    main()