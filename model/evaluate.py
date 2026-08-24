"""
evaluate.py

Runs the fine-tuned Social Mind sentiment model against the held-out test
set and reports the metrics referenced in Section 3.2 / 4.1 of the
technical report: accuracy, precision, recall, and F1-score.
"""

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "model/social_mind_sentiment_model"


def load_trained_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return model, tokenizer


def predict_batch(texts, model, tokenizer):
    inputs = tokenizer(
        texts, padding=True, truncation=True, max_length=128, return_tensors="pt"
    )
    with torch.no_grad():
        outputs = model(**inputs)
    preds = torch.argmax(outputs.logits, dim=-1).tolist()
    return preds


def run_evaluation(test_csv="data/test.csv"):
    model, tokenizer = load_trained_model()
    test_df = pd.read_csv(test_csv)

    preds = predict_batch(test_df["clean_text"].tolist(), model, tokenizer)
    labels = test_df["label"].tolist()

    print("=== Social Mind Sentiment Model — Test Set Evaluation ===\n")
    print(classification_report(labels, preds, digits=4))
    print("\nConfusion Matrix:")
    print(confusion_matrix(labels, preds))

    return preds, labels


if __name__ == "__main__":
    run_evaluation()
