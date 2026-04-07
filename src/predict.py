from pathlib import Path
import joblib


MODEL_PATH = "models/public_ticket_classifier_baseline.pkl"


def load_model(model_path: str = MODEL_PATH):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}")
    return joblib.load(path)


def predict_ticket(text: str, model) -> str:
    """
    Predict the class of a single ticket text.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text must be a non-empty string.")
    
    prediction = model.predict([text])[0]
    return prediction


def predict_ticket_with_confidence(text: str,model):
    """
    Predict the class of a single ticket text and return confidence scores.
    Works when the model supports predict_proba(), such as Logistic Regression.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text must be a non-empty string.")
    
    prediction = model.predict([text])[0]

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([text])[0]
        classes = model.classes_
        confidence_scores = dict(zip(classes, probabilities))
        return prediction, confidence_scores
    
    return prediction, None


if __name__ == "__main__":
    model = load_model()

    sample_tickets = [
        "Users cannot log into the ERP system this morning.",
        "Please reset my password and unlock my account.",
        "The printer on the second floor is jammed again.",
        "There are repeated failed login attempts on the admin account.",
        "Please install Microsoft Office on my new laptop."
    ]

    print("Ticket Classification Predictions:\n")

    for ticket in sample_tickets:
        predicted_label, confidence_scores = predict_ticket_with_confidence(ticket, model)

        print(f"Ticket: {ticket}")
        print(f"Predicted Category: {predicted_label}")

        if confidence_scores is not None:
            sorted_scores = sorted(
                confidence_scores.items(),
                key=lambda item: item[1],
                reverse=True
            )
            print("Confidence Scores:")
            for label, score in sorted_scores:
                print(f" {label}: {score:.4f}")

        print("-" * 60)