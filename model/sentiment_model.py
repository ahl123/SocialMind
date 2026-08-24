"""
sentiment_model.py

Loads BERTurk-Social and fine-tunes it on the Winvoker Turkish sentiment
dataset for the Social Mind sentiment/context classification component.

Model source: https://huggingface.co/YSKartal/berturk-social-5m (BERTurk-Social,
a RoBERTa model pretrained on 5M Turkish social media messages by Bahadir Altun
and YSKartal, https://github.com/ibahadiraltun/nededimben)
"""

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

MODEL_NAME = "YSKartal/berturk-social-5m"  # BERTurk-Social: RoBERTa pretrained on 5M Turkish social media messages
NUM_LABELS = 3  # positive / negative / neutral


def load_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    )
    return model, tokenizer


def tokenize_function(examples, tokenizer):
    return tokenizer(
        examples["clean_text"], padding="max_length", truncation=True, max_length=128
    )


def compute_metrics(eval_pred):
    """Reports accuracy, precision, recall, and F1 — as described in Section 3.2."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted"
    )
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def train_model(train_csv="data/train.csv", val_csv="data/validation.csv"):
    model, tokenizer = load_model_and_tokenizer()

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    train_ds = Dataset.from_pandas(train_df)
    val_ds = Dataset.from_pandas(val_df)

    train_ds = train_ds.map(lambda x: tokenize_function(x, tokenizer), batched=True)
    val_ds = val_ds.map(lambda x: tokenize_function(x, tokenizer), batched=True)

    training_args = TrainingArguments(
        output_dir="model/checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=4,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        # Early stopping, as described in Section 3.2 overfitting-prevention plan
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()
    return trainer, tokenizer


if __name__ == "__main__":
    trainer, tokenizer = train_model()
    trainer.save_model("model/social_mind_sentiment_model")
    tokenizer.save_pretrained("model/social_mind_sentiment_model")
    print("Model training complete. Saved to model/social_mind_sentiment_model")
