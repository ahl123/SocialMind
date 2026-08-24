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
BATCH_SIZE = 64


def load_trained_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def predict_batch(texts, model, tokenizer, device):
    preds = []
    for i in range(0, len(texts), BATCH_SIZE):
        chunk = texts[i : i + BATCH_SIZE]
        inputs = tokenizer(
            chunk, padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        preds.extend(torch.argmax(outputs.logits, dim=-1).tolist())
    return preds


def run_evaluation(test_csv="data/test.csv"):
    model, tokenizer, device = load_trained_model()
    test_df = pd.read_csv(test_csv)

    preds = predict_batch(test_df["clean_text"].tolist(), model, tokenizer, device)
    labels = test_df["label"].tolist()

    print("=== Social Mind Sentiment Model — Test Set Evaluation ===\n")
    print(classification_report(labels, preds, digits=4))
    print("\nConfusion Matrix:")
    print(confusion_matrix(labels, preds))

    return preds, labels


if __name__ == "__main__":
    run_evaluation()
