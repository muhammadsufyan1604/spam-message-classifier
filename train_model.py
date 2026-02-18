"""
Spam Message Classifier - Training Script
"""

import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path, encoding="latin-1")
    data = data.iloc[:, :2]
    data.columns = ["label", "message"]
    data["label"] = data["label"].map({"ham": 0, "spam": 1})
    return data


def train_spam_model(data: pd.DataFrame):
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(data["message"])
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = MultinomialNB()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, vectorizer, accuracy


def save_artifacts(model, vectorizer):
    with open("spam_model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)


def main():
    data = load_data("spam.csv")
    model, vectorizer, accuracy = train_spam_model(data)
    save_artifacts(model, vectorizer)

    print("✅ Model trained successfully")
    print(f"🎯 Accuracy: {accuracy:.2f}")
    print("💾 Model and vectorizer saved")


if __name__ == "__main__":
    main()
