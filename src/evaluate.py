import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report


def load_model(model_path: str):
    return joblib.load(model_path)


def create_validation_set() -> pd.DataFrame:
    """
    Create a tougher manual validation set
    not generated from the same templates.
    """
    validation_data = [
        ("vpn is down at head office", "Network Issue"),
        ("printer on second floor is jammed", "Hardware Issue"),
        ("please reset my password urgently", "Access Request"),
        ("staff laptop infected with malware", "Security Incident"),
        ("install zoom on new laptop", "Service Request"),
        ("outlook keeps crashing after launch", "Software/Application Issue"),
        ("wifi keeps disconnecting", "Network Issue"),
        ("user account locked after failed login", "Access Request"),
        ("strange login attempts detected", "Security Incident"),
        ("crm system not loading", "Software/Application Issue"),
    ]

    df = pd.DataFrame(validation_data, columns=["ticket_text", "category"])
    return df


def evaluate_model(model, df: pd.DataFrame):
    X = df["ticket_text"]
    y_true = df["category"]

    y_pred = model.predict(X)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=model.classes_
    )

    plt.figure(figsize=(10,6))
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.title("Confusion Matrix - Validation Set")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    model_path = "models/ticket_classifier.pkl"

    model = load_model(model_path)
    validation_df = create_validation_set()
    
    evaluate_model(model, validation_df)