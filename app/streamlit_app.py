from pathlib import Path
import sys

import streamlit as st

# Add project root to python path so that we can import from src
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.predict import load_model, predict_ticket_with_confidence # noqa: E402

st.set_page_config(
    page_title="IT Ticket Classifier",
    page_icon="🎫",
    layout="centered"
)


@st.cache_resource
def get_model():
    return load_model("models/public_ticket_classifier_balanced.pkl")


def main():
    st.title("IT Support Ticket Classifier")
    st.write(
        "Paste a support ticket below and the model will predict its category."
    )

    st.subheader("Possible Categories")
    st.write("- Incident")
    st.write("- Request")
    st.write("- Problem")
    st.write("- Change")

    user_input = st.text_area(
        "Enter ticket text",
        height=180,
        placeholder="Example: Users cannot log into the ERP system this morning."
    )

    if st.button("Predict Category"):
        if not user_input.strip():
            st.warning("Please enter some ticket text before predicting.")
            return
        
        try:
            model = get_model()
            predicted_label, confidence_scores = predict_ticket_with_confidence(
                user_input,
                model
            )

            st.success(f"Predicted Category: **{predicted_label}**")

            if confidence_scores is not None:
                st.subheader("Confidence Scores")

                sorted_scores = sorted(
                    confidence_scores.items(),
                    key=lambda item: item[1],
                    reverse=True
                )

                for label, score in sorted_scores:
                    st.write(f"**{label}**: {score:.4f}")
                    st.progress(float(score))

        except Exception as e:
            st.error("An error occurred: {e}")

    st.markdown("---")
    st.caption("Built with Streamlit and a TF-IDF + Logistic Regression model.")

if __name__ == "__main__":
    main()