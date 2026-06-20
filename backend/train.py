"""
Trains a TF-IDF + Logistic Regression spam/ham classifier on the combined
English + Bangla SMS dataset.

Uses a combination of word n-grams and character n-grams so the model
works reasonably on both English (space-separated) and Bangla (a script
where char n-grams help capture morphology) without language-specific
tokenization.

Outputs:
  model/vectorizer.joblib
  model/classifier.joblib
  model/metrics.json
"""
import json
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion
from scipy.sparse import hstack


def clean_text(text: str) -> str:
    """Light normalization: lowercase (for Latin script), collapse whitespace,
    strip control chars. Bangla has no case, so lowercasing is a no-op there."""
    text = str(text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    df = pd.read_csv("data/combined.csv")
    df["text_clean"] = df["text"].apply(clean_text)

    X = df["text_clean"]
    y = df["label_id"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    # Word-level TF-IDF (good for English)
    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=8000,
        sublinear_tf=True,
    )

    # Char-level TF-IDF (good for Bangla + catches obfuscation like "fr33")
    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=2,
        max_features=8000,
        sublinear_tf=True,
    )

    print("Fitting vectorizers...")
    X_train_word = word_vectorizer.fit_transform(X_train)
    X_train_char = char_vectorizer.fit_transform(X_train)
    X_train_combined = hstack([X_train_word, X_train_char])

    X_test_word = word_vectorizer.transform(X_test)
    X_test_char = char_vectorizer.transform(X_test)
    X_test_combined = hstack([X_test_word, X_test_char])

    print("Training classifier...")
    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        C=5.0,
    )
    clf.fit(X_train_combined, y_train)

    y_pred = clf.predict(X_test_combined)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["ham", "spam"], output_dict=True)

    print(f"Accuracy: {acc:.4f}")
    print(f"F1 (spam): {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    # Save artifacts
    joblib.dump(word_vectorizer, "model/word_vectorizer.joblib")
    joblib.dump(char_vectorizer, "model/char_vectorizer.joblib")
    joblib.dump(clf, "model/classifier.joblib")

    with open("model/metrics.json", "w") as f:
        json.dump({
            "accuracy": acc,
            "f1_spam": f1,
            "report": report,
            "train_size": len(X_train),
            "test_size": len(X_test),
        }, f, indent=2)

    print("Saved model artifacts to model/")


if __name__ == "__main__":
    main()
