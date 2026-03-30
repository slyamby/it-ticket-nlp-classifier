import re
from pathlib import Path

import pandas as pd


def clean_text(text: str) -> str:
    """
    Clean ticket text for NLP processing.
    """

    text = text.lower()

    # remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataset(input_path: str) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    
    # create cleaned text column
    df["cleaned_text"] = df["ticket_text"].apply(clean_text)

    return df


def save_preprocessed_dataset(df: pd.DataFrame) -> Path:
    output_dir = Path("data/preprocessed")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "cleaned_tickets.csv"
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    input_file = "data/raw/synthetic_tickets.csv"

    df = preprocess_dataset(input_file)
    output_path = save_preprocessed_dataset(df)

    print(f"Preprocessed dataset saved to: {output_path}")
    print(df.head())

