from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
)


def load_public_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    df["language"] = df["language"].astype(str).str.strip().str.lower()
    df = df[df["language"].isin(["english", "en"])].copy()
    df = df.dropna(subset=["subject", "body", "type"])

    df["text"] = df["subject"].astype(str) + " " + df["body"].astype(str)

    return df


def load_model(model_path: str):
    return joblib.load(model_path)


def evaluate_model(model, df: pd.DataFrame):
    X = df["text"]
    y_true = df["type"]

    y_pred = model.predict(X)

    accuracy = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {accuracy:.4f}\n")

    print("Classification Report:")
    print(classification_report(y_true, y_pred))

    return y_true, y_pred


def plot_confusion_matrix(y_true, y_pred, labels, output_path: str):
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax)
    plt.title("Confusion Matrix - Public Ticket Classifier")
    plt.xticks(rotation=45)
    plt.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Confusion matrix saved to: {output_file}")


def show_misclassified_examples(df: pd.DataFrame, y_true, y_pred, num_examples: int = 10):
    results = df.copy().reset_index(drop=True)
    results["actual"] = y_true.reset_index(drop=True)
    results["predicted"] = pd.Series(y_pred)

    misclassified = results[results["actual"] != results["predicted"]].copy()

    print(f"\nNumber of misclassified examples: {len(misclassified)}\n")

    if misclassified.empty:
        print("No misclassified examples found.")
        return

    columns_to_show = ["subject", "body", "actual", "predicted"]
    print(misclassified[columns_to_show].head(num_examples).to_string(index=False))


if __name__ == "__main__":
    data_path = "data/public/multilingual_support_tickets.csv"
    model_path = "models/public_ticket_classifier.pkl"

    df = load_public_data(data_path)

    # Use the same split style as training for a fair evaluation
    from sklearn.model_selection import train_test_split

    X = df["text"]
    y = df["type"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    test_df = df.loc[X_test.index].copy()

    model = load_model(model_path)

    y_true, y_pred = evaluate_model(model, test_df)

    labels = sorted(df["type"].unique())
    plot_confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
        output_path="reports/figures/public_confusion_matrix.png"
    )

    show_misclassified_examples(test_df, y_true, y_pred, num_examples=10)