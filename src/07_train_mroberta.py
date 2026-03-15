"""
mRoBERTa.py — Multilingual BERT (mBERT) Fine-Tuning for 4-class Fake News Detection

Uses HuggingFace Transformers `Trainer` API with weighted cross-entropy loss
to handle class imbalance. Logs to TensorBoard and optionally to Weights & Biases.
"""

# =============================================================================
# Imports
# =============================================================================
import os
import random
import shutil

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd

try:
    import wandb
    WANDB_AVAILABLE = True
except Exception:
    wandb = None
    WANDB_AVAILABLE = False

# =============================================================================
# Configuration
# =============================================================================
os.environ["TOKENIZERS_PARALLELISM"] = "false"

CONFIG = {
    "seed": 42,
    "model_name": "google-bert/bert-base-multilingual-cased",
    "max_len": 64,
    "batch_size": 32,
    "learning_rate": 2e-5,
    "epochs": 5,
    "num_labels": 4,
    "data_path": "/kaggle/input/datasets/itsbim/new-dataset-4labels",
    "output_dir": "./kaggle_output/saved_model",
    "log_dir": "./kaggle_output/logs",
    "wandb_project": "DAT-detection-project",
    "run_name": "mroberta_4class",
    "target_names": ["neutral (0)", "positive (1)", "negative (2)", "toxic (3)"],
    "split_files": {
        "train": ["augmented_train_eng_data.csv", "augmented_train_vi_data.csv"],
        "val": ["val_eng_data.csv", "val_vi_data.csv"],
        "test": ["test_eng_data.csv", "test_vi_data.csv"],
    },
}


# =============================================================================
# Reproducibility
# =============================================================================
def set_seed(seed: int = 42) -> None:
    """Set random seeds for torch, numpy, and the stdlib random module."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# Data Loading
# =============================================================================
def load_split(file_list: list, data_path: str) -> pd.DataFrame:
    """Load and concatenate CSV files for a single data split."""
    parts = []
    for fname in file_list:
        df = pd.read_csv(f"{data_path}/{fname}")
        if "content" not in df.columns or "label" not in df.columns:
            raise ValueError(f"{fname} must contain 'content' and 'label' columns.")
        parts.append(df[["content", "label"]].copy())
    out = pd.concat(parts, ignore_index=True)
    out = out.dropna(subset=["content", "label"]).reset_index(drop=True)
    return out


def prepare_labels(train_df, val_df, test_df):
    """Ensure integer labels in [0, num_labels-1]."""
    if not pd.api.types.is_numeric_dtype(train_df["label"]):
        label_values = sorted(train_df["label"].astype(str).unique().tolist())
        label2id = {v: i for i, v in enumerate(label_values)}

        def _map(df, split):
            raw = df["label"].astype(str)
            unknown = sorted(set(raw.unique()) - set(label2id.keys()))
            if unknown:
                raise ValueError(f"Unknown labels in {split}: {unknown}")
            return raw.map(label2id).astype(np.int32)

        train_df["label"] = _map(train_df, "train")
        val_df["label"] = _map(val_df, "val")
        test_df["label"] = _map(test_df, "test")
    else:
        for df in [train_df, val_df, test_df]:
            df["label"] = df["label"].astype(np.int32)

    y_train = train_df["label"].to_numpy().astype(np.int64)
    y_val = val_df["label"].to_numpy().astype(np.int64)
    y_test = test_df["label"].to_numpy().astype(np.int64)
    return y_train, y_val, y_test


# =============================================================================
# Dataset
# =============================================================================
class FakeNewsDataset(Dataset):
    """PyTorch Dataset wrapping tokenized encodings and integer labels."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# =============================================================================
# Metrics
# =============================================================================
def compute_metrics(eval_pred):
    """Compute accuracy for the Trainer evaluation loop."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": (preds == labels).mean()}


# =============================================================================
# Weighted Trainer
# =============================================================================
class WeightedTrainer(Trainer):
    """Trainer subclass that applies class-weight-adjusted CrossEntropyLoss."""

    def __init__(self, class_weights_tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._class_weights = class_weights_tensor

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fn = torch.nn.CrossEntropyLoss(
            weight=self._class_weights.to(logits.device)
        )
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


# =============================================================================
# Evaluation
# =============================================================================
def final_evaluation(trainer, test_dataset, y_test, target_names, cfg):
    """Run final test-set evaluation and print classification report."""
    results = trainer.evaluate(test_dataset)
    print(f"\nTest loss: {results['eval_loss']:.4f} | "
          f"Test accuracy: {results['eval_accuracy']:.4f}")

    predictions = trainer.predict(test_dataset)
    y_pred = np.argmax(predictions.predictions, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names, digits=4))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(np.array2string(cm))

    # wandb logging
    if WANDB_AVAILABLE and wandb.run is not None:
        wandb.log({"test_accuracy": float(results["eval_accuracy"])})
        wandb.run.summary["confusion_matrix_text"] = np.array2string(cm)
        wandb.log({
            "confusion_matrix": wandb.plot.confusion_matrix(
                probs=None,
                y_true=y_test.tolist(),
                preds=y_pred.tolist(),
                class_names=target_names,
            )
        })


# =============================================================================
# Artifact Saving
# =============================================================================
def save_artifacts(model, tokenizer, cfg):
    """Save model, tokenizer, and create a zip archive."""
    save_dir = cfg["output_dir"]
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    zip_path = shutil.make_archive("transformer_results", "zip", "./kaggle_output")
    print(f"\nModel and tokenizer saved. Zip ready: {zip_path}")

    if WANDB_AVAILABLE and wandb.run is not None:
        artifact = wandb.Artifact("mroberta_artifacts", type="model")
        artifact.add_dir(save_dir)
        wandb.log_artifact(artifact)
        wandb.finish()
        print("Logged model artifact to Weights & Biases.")


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    set_seed(CONFIG["seed"])

    # --- GPU check ---
    device_count = torch.cuda.device_count()
    print(f"Detected GPU(s): "
          f"{[torch.cuda.get_device_name(i) for i in range(device_count)]}")
    if device_count < 2:
        print(f"Warning: Found {device_count} GPU(s). Multi-GPU training expects 2.")

    # --- Load & prepare data ---
    sf = CONFIG["split_files"]
    train_df = load_split(sf["train"], CONFIG["data_path"])
    val_df = load_split(sf["val"], CONFIG["data_path"])
    test_df = load_split(sf["test"], CONFIG["data_path"])
    y_train, y_val, y_test = prepare_labels(train_df, val_df, test_df)

    # --- Tokenize ---
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
    train_enc = tokenizer(train_df["content"].tolist(), padding="max_length",
                          truncation=True, max_length=CONFIG["max_len"],
                          return_tensors="pt")
    val_enc = tokenizer(val_df["content"].tolist(), padding="max_length",
                        truncation=True, max_length=CONFIG["max_len"],
                        return_tensors="pt")
    test_enc = tokenizer(test_df["content"].tolist(), padding="max_length",
                         truncation=True, max_length=CONFIG["max_len"],
                         return_tensors="pt")

    train_dataset = FakeNewsDataset(train_enc, y_train)
    val_dataset = FakeNewsDataset(val_enc, y_val)
    test_dataset = FakeNewsDataset(test_enc, y_test)

    # --- Class weights ---
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32)

    # --- Model ---
    os.makedirs(CONFIG["log_dir"], exist_ok=True)
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG["model_name"], num_labels=CONFIG["num_labels"],
    )

    # --- wandb init ---
    if WANDB_AVAILABLE:
        wandb.init(
            project=CONFIG["wandb_project"],
            name=CONFIG["run_name"],
            config={k: v for k, v in CONFIG.items() if k != "split_files"},
            reinit=True,
        )

    bs_per_device = CONFIG["batch_size"] // max(device_count, 1)
    training_args = TrainingArguments(
        output_dir=CONFIG["output_dir"],
        num_train_epochs=CONFIG["epochs"],
        per_device_train_batch_size=bs_per_device,
        per_device_eval_batch_size=bs_per_device,
        learning_rate=CONFIG["learning_rate"],
        logging_dir=CONFIG["log_dir"],
        logging_strategy="epoch",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        report_to=["tensorboard", "wandb"] if WANDB_AVAILABLE else ["tensorboard"],
        run_name=CONFIG["run_name"],
    )

    trainer = WeightedTrainer(
        class_weights_tensor=class_weights_tensor,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # --- Train ---
    print(f"Training starts with {device_count} GPU(s)")
    trainer.train()

    # --- Evaluate ---
    final_evaluation(trainer, test_dataset, y_test, CONFIG["target_names"], CONFIG)

    # --- Save ---
    save_artifacts(model, tokenizer, CONFIG)
