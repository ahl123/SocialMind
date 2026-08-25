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
import torch.nn as nn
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


class WeightedTrainer(Trainer):
    """Trainer that applies per-class loss weights to counteract the Winvoker
    dataset's class imbalance (negative examples are ~11% of the data and
    were under-detected by the unweighted model — 0.75 recall vs 0.97+ for
    the other two classes)."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_class_weights(labels):
    """Balanced class weights: weight_i = n_samples / (n_classes * count_i)."""
    counts = np.bincount(labels, minlength=NUM_LABELS)
    weights = len(labels) / (NUM_LABELS * counts)
    return torch.tensor(weights, dtype=torch.float32)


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

    class_weights = compute_class_weights(train_df["label"].to_numpy())

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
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
