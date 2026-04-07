from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score


def load_public_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    df["language"] = df["language"].astype(str).str.strip().str.lower()
    df = df[df["language"].isin(["english", "en"])].copy()

    # keep only rows with target
    df = df.dropna(subset=["type"]).copy()

    # fill missing text fields safely
    df["subject"] = df["subject"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)

    # combine text
    df["text"] = (df["subject"] + " " + df["body"]).str.strip()

    # remove rows where combined text is empty
    df = df[df["text"] != ""].copy()

    # final safety cleanup
    df = df.dropna(subset=["text"]).copy()

    return df


def build_pipeline(class_weight=None) -> Pipeline:
    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                min_df=2
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight=class_weight
            )
        )
    ])
    return pipeline


def train_and_evaluate(model_name: str, pipeline: Pipeline, X_train, X_test, y_train, y_test):
    # extra protection against any remaining missing values
    X_train = X_train.fillna("")
    X_test = X_test.fillna("")

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=False)

    print(f"\n{'=' * 60}")
    print(f"{model_name}")
    print(f"{'=' * 60}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

    return pipeline, accuracy


def save_model(model: Pipeline, filename: str) -> Path:
    output_path = Path(filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path


if __name__ == "__main__":
    file_path = "data/public/multilingual_support_tickets.csv"
    df = load_public_data(file_path)

    print("Dataset shape:", df.shape)
    print("\nClass distribution:")
    print(df["type"].value_counts())

    print("\nMissing values in text:", df["text"].isna().sum())
    print("Empty text rows:", (df["text"].str.strip() == "").sum())
    print("Missing values in type:", df["type"].isna().sum())

    X = df["text"]
    y = df["type"]

    print("\nMissing values in X before split:", X.isna().sum())
    print("Missing values in y before split:", y.isna().sum())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nMissing values in X_train:", X_train.isna().sum())
    print("Missing values in X_test:", X_test.isna().sum())

    baseline_pipeline = build_pipeline(class_weight=None)
    balanced_pipeline = build_pipeline(class_weight="balanced")

    baseline_model, baseline_accuracy = train_and_evaluate(
        "Baseline Logistic Regression",
        baseline_pipeline,
        X_train,
        X_test,
        y_train,
        y_test
    )

    balanced_model, balanced_accuracy = train_and_evaluate(
        "Balanced Logistic Regression",
        balanced_pipeline,
        X_train,
        X_test,
        y_train,
        y_test
    )

    baseline_path = save_model(
        baseline_model,
        "models/public_ticket_classifier_baseline.pkl"
    )
    balanced_path = save_model(
        balanced_model,
        "models/public_ticket_classifier_balanced.pkl"
    )

    print(f"\nBaseline model saved to: {baseline_path}")
    print(f"Balanced model saved to: {balanced_path}")

    if balanced_accuracy > baseline_accuracy:
        print("\nBalanced model has higher overall accuracy.")
    elif balanced_accuracy < baseline_accuracy:
        print("\nBaseline model has higher overall accuracy.")
    else:
        print("\nBoth models have the same overall accuracy.")