"""
prepare_data.py

Loads and preprocesses the Winvoker Turkish Sentiment Analysis Dataset
for use in the Social Mind sentiment/context classification component.

Dataset source: https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset
Contains ~492,782 labeled Turkish sentences (positive / negative / neutral).
"""

import re
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

# Winvoker's raw "label" column is the string "Positive" / "Negative" / "Notr".
# Map to integer class ids matching NUM_LABELS in model/sentiment_model.py.
LABEL2ID = {"Negative": 0, "Notr": 1, "Positive": 2}


def load_raw_dataset():
    """Load the Winvoker Turkish sentiment dataset from Hugging Face."""
    dataset = load_dataset("winvoker/turkish-sentiment-analysis-dataset")
    df = pd.DataFrame(dataset["train"])
    return df


def clean_text(text: str) -> str:
    """Basic Turkish social-media-style text cleaning."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)      # remove URLs
    text = re.sub(r"@\w+", "", text)                   # remove mentions
    text = re.sub(r"#(\w+)", r"\1", text)               # keep hashtag text, drop symbol
    text = re.sub(r"\s+", " ", text).strip()            # collapse whitespace
    return text


def prepare_dataset(save_path: str = "data/processed_dataset.csv"):
    """Full pipeline: load, clean, deduplicate, split, and save."""
    df = load_raw_dataset()

    # Expect columns like 'text' and 'label' — adjust names if the actual
    # dataset schema differs slightly on load.
    df = df.rename(columns={c: c.lower() for c in df.columns})
    text_col = "text" if "text" in df.columns else df.columns[0]
    label_col = "label" if "label" in df.columns else df.columns[1]

    df["clean_text"] = df[text_col].apply(clean_text)
    df = df.drop_duplicates(subset=["clean_text"])
    df = df[df["clean_text"].str.len() > 0]

    df[label_col] = df[label_col].map(LABEL2ID)
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(int)

    # 70 / 15 / 15 split as described in Section 3.2 of the technical report
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=df[label_col]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df[label_col]
    )

    train_df.to_csv("data/train.csv", index=False)
    val_df.to_csv("data/validation.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    print(f"Train: {len(train_df)} | Validation: {len(val_df)} | Test: {len(test_df)}")
    return train_df, val_df, test_df


if __name__ == "__main__":
    prepare_dataset()
