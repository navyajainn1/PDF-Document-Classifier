from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

import joblib


def train_model(documents, labels):

    # Convert text to TF-IDF vectors
    vectorizer = TfidfVectorizer(max_features=5000)

    X = vectorizer.fit_transform(documents)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    model = MultinomialNB()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\nAccuracy: {accuracy:.2f}\n")

    print(classification_report(y_test, predictions))

    return model, vectorizer


def save_model(model, vectorizer):

    joblib.dump(model, "models/pdf_classifier.pkl")

    joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

    print("Model Saved Successfully")