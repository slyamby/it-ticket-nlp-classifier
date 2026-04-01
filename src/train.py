from pathlib import Path
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    required_columns = ["cleaned_text", "category"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    df = df.dropna(subset=required_columns).copy()
    return df


def build_pipeline() -> Pipeline:
    pipeline = Pipeline([
        (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            ngram_range=(1,2),
            min_df=1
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


def train_model(df: pd.DataFrame):
    X = df["cleaned_text"]
    y = df["category"]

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

    return pipeline, accuracy, report, X_test, y_test, y_pred


def save_model(model: Pipeline, output_path: str = "models/ticket_classifier.pkl") -> Path:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output_file)
    return output_file


if __name__ == "__main__":
    input_file = "data/preprocessed/cleaned_tickets.csv"

    df = load_data(input_file)
    model, accuracy, report, X_test, y_test, y_pred = train_model(df)
    model_path = save_model(model)

    print(f"Model saved to: {model_path}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)
