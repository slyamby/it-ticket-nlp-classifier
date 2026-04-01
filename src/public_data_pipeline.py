import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score


def load_public_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    # Keep English tickets only
    df = df[df["language"].str.lower() == "en"].copy()

    # remove missing values
    df = df.dropna(subset=["subject", "body", "type"])

    # combine subject and body
    df["text"] = df["subject"] + " " + df["body"]

    return df


def build_pipeline():
    pipeline = Pipeline([
        (
            "tfdif",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1,2),
                min_df=2
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])
    return pipeline


def train_public_model(df: pd.DataFrame):
    X = df["text"]
    y = df["type"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
        )
    
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    return pipeline, accuracy, report


def save_model(model, filename="models/public_ticket_classifier.pkl"):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, path)
    return path


if __name__ == "__main__":
    file_path = "data/public/multilingual_support_tickets.csv"

    df = load_public_data(file_path)

    print("Dataset shape:", df.shape)
    print("\nTicket type distribution:")
    print(df["type"].value_counts())

    model, accuracy, report = train_public_model(df)

    model_path = save_model(model)

    print(f"\nModel saved to: {model_path}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)
