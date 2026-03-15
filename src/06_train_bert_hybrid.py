"""
BertwCNN_BILSTM.py — Hybrid mBERT + Dual-Stream Attentive CNN-BiLSTM (4-class)

Architecture:
  - Frozen mBERT backbone extracts contextual embeddings.
  - Stream 1: Multi-channel CNN (kernel 3,4,5) with global max-pooling.
  - Stream 2: BiLSTM with dot-product attention.
  - Fusion head: BatchNorm -> Dense(128) -> Dropout -> Classifier(num_classes).

Supports multi-GPU via DataParallel, TensorBoard, and optional W&B logging.
"""

# =============================================================================
# Imports
# =============================================================================
import os
import re
import random
import shutil
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import BertTokenizer, BertModel
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from tqdm.auto import tqdm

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
    "bert_name": "google-bert/bert-base-multilingual-cased",
    "max_len": 64,
    "learning_rate": 1e-3,
    "epochs": 10,
    "patience": 3,
    "num_classes": 4,
    "id2label": {0: "neutral", 1: "positive", 2: "negative", 3: "toxic"},
    "data_path": "/kaggle/input/datasets/itsbim/new-dataset-4labels",
    "result_root": "result/mbert_dualstream",
    "wandb_project": "DAT-detection-project",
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
    """Set random seeds for torch, numpy, and stdlib random."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# Data Loading & Cleaning
# =============================================================================
def load_split(file_list: list, data_path: str) -> pd.DataFrame:
    """Load and concatenate CSV files for a single split."""
    frames = []
    for fname in file_list:
        df = pd.read_csv(f"{data_path}/{fname}")
        for col in ["content", "label"]:
            if col not in df.columns:
                raise ValueError(f"{fname} is missing required column: {col}")
        frames.append(df[["content", "label"]].copy())
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["content", "label"]).reset_index(drop=True)
    return out


def clean_content(text: str) -> str:
    """Remove URLs, @mentions, #hashtags, and collapse whitespace."""
    text = "" if pd.isna(text) else str(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def prepare_labels(train_df, val_df, test_df):
    """Convert labels to int64 arrays (handling string or numeric labels)."""
    if pd.api.types.is_numeric_dtype(train_df["label"]):
        for df in [train_df, val_df, test_df]:
            df["label"] = df["label"].astype(np.int32)
    else:
        label_values = sorted(train_df["label"].astype(str).unique().tolist())
        label2id = {v: i for i, v in enumerate(label_values)}
        for df, name in [(train_df, "train"), (val_df, "val"), (test_df, "test")]:
            raw = df["label"].astype(str)
            unknown = sorted(set(raw.unique()) - set(label2id.keys()))
            if unknown:
                raise ValueError(f"Unknown labels in {name}: {unknown}")
            df["label"] = raw.map(label2id).astype(np.int32)

    y_train = train_df["label"].to_numpy().astype(np.int64)
    y_val = val_df["label"].to_numpy().astype(np.int64)
    y_test = test_df["label"].to_numpy().astype(np.int64)
    return y_train, y_val, y_test


# =============================================================================
# Tokenization
# =============================================================================
def encode_texts(texts: list, tokenizer, max_len: int):
    """Tokenize a list of strings and return input_ids + attention_mask tensors."""
    safe = [t if isinstance(t, str) else "" for t in texts]
    encoded = tokenizer(
        safe, padding="max_length", truncation=True,
        max_length=max_len, return_tensors="pt",
    )
    return encoded["input_ids"], encoded["attention_mask"]


# =============================================================================
# Dataset
# =============================================================================
class TextDataset(Dataset):
    """PyTorch Dataset for BERT input_ids, attention_mask, and labels."""

    def __init__(self, input_ids, attention_mask, labels):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


# =============================================================================
# Model Architecture
# =============================================================================
class DotProductAttention(nn.Module):
    """Learnable query-based dot-product attention over a sequence."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(hidden_dim, 1) * 0.01)

    def forward(self, inputs, mask=None):
        scores = torch.matmul(inputs, self.query)
        if mask is not None:
            attn_mask = mask.unsqueeze(-1).float()
            scores = scores + (1.0 - attn_mask) * -1e9
        weights = torch.softmax(scores, dim=1)
        return (inputs * weights).sum(dim=1)


class HybridBertCNNBiLSTM(nn.Module):
    """
    Dual-stream model: frozen BERT -> (CNN ‖ BiLSTM+Attention) -> Fusion -> Classifier.

    Stream 1 (CNN): Multi-channel Conv1d (kernel 3,4,5) + global max-pool.
    Stream 2 (BiLSTM): Bidirectional LSTM + dot-product attention.
    Fusion: Concat -> BatchNorm -> Dense(128) -> Dropout -> Dense(num_classes).
    """

    def __init__(self, bert_backbone, num_classes: int, max_len: int = 64):
        super().__init__()
        self.bert = bert_backbone
        hidden_size = bert_backbone.config.hidden_size  # 768

        self.spatial_dropout = nn.Dropout2d(0.1)

        # Stream 1: Multi-channel CNN
        self.convs = nn.ModuleList([
            nn.Conv1d(hidden_size, 128, kernel_size=k) for k in [3, 4, 5]
        ])

        # Stream 2: BiLSTM + Attention
        self.bilstm = nn.LSTM(hidden_size, 64, batch_first=True, bidirectional=True)
        self.attention = DotProductAttention(128)  # 64*2

        # Fusion head
        fused_dim = 128 * 3 + 128
        self.bn = nn.BatchNorm1d(fused_dim)
        self.fc1 = nn.Linear(fused_dim, 128)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq = bert_out.last_hidden_state
        seq = self.spatial_dropout(seq.unsqueeze(1)).squeeze(1)

        # Stream 1: CNN
        x_cnn = seq.transpose(1, 2)
        pools = [torch.relu(conv(x_cnn)).max(dim=2).values for conv in self.convs]
        cnn_feat = torch.cat(pools, dim=1)

        # Stream 2: BiLSTM + Attention
        lstm_out, _ = self.bilstm(seq)
        attn_feat = self.attention(lstm_out, mask=attention_mask)

        # Fusion
        fused = torch.cat([cnn_feat, attn_feat], dim=1)
        fused = self.bn(fused)
        fused = torch.relu(self.fc1(fused))
        fused = self.dropout(fused)
        return self.classifier(fused)


# =============================================================================
# Training Loop
# =============================================================================
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    """Run one training epoch; return average loss and accuracy."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    bar = tqdm(loader, desc="[Train]", leave=False)
    for batch in bar:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(ids, mask)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
        bar.set_postfix(loss=total_loss / total, acc=correct / total)
    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    """Run validation; return average loss and accuracy."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for batch in tqdm(loader, desc="[Val]", leave=False):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits = model(ids, mask)
        loss = loss_fn(logits, labels)
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


# =============================================================================
# Evaluation
# =============================================================================
@torch.no_grad()
def test_evaluate(model, loader, device, target_names):
    """Final evaluation on test set: classification report + confusion matrix."""
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        preds = model(ids, mask).argmax(1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(batch["labels"].numpy())
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    print("\nClassification Report (Test Set):")
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(np.array2string(cm))

    acc = accuracy_score(y_true, y_pred)
    print(f"\nTest Accuracy: {acc:.4f}")
    return y_pred, y_true, acc


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    set_seed(CONFIG["seed"])

    # --- GPU setup ---
    device_count = torch.cuda.device_count()
    if device_count == 0:
        raise RuntimeError("No GPU detected. Please switch to a GPU runtime.")
    device = torch.device("cuda")
    global_batch = 64 if device_count >= 2 else 32

    # --- Load data ---
    sf = CONFIG["split_files"]
    train_df = load_split(sf["train"], CONFIG["data_path"])
    val_df = load_split(sf["val"], CONFIG["data_path"])
    test_df = load_split(sf["test"], CONFIG["data_path"])

    # Clean text
    for df in [train_df, val_df, test_df]:
        df["content_clean"] = df["content"].apply(clean_content)

    y_train, y_val, y_test = prepare_labels(train_df, val_df, test_df)
    num_classes = int(np.max(y_train)) + 1
    target_names = [CONFIG["id2label"].get(i, f"class_{i}") for i in range(num_classes)]

    # --- Tokenize ---
    tokenizer = BertTokenizer.from_pretrained(CONFIG["bert_name"])
    train_ids, train_mask = encode_texts(train_df["content_clean"].tolist(),
                                         tokenizer, CONFIG["max_len"])
    val_ids, val_mask = encode_texts(val_df["content_clean"].tolist(),
                                     tokenizer, CONFIG["max_len"])
    test_ids, test_mask = encode_texts(test_df["content_clean"].tolist(),
                                       tokenizer, CONFIG["max_len"])

    train_loader = DataLoader(TextDataset(train_ids, train_mask, y_train),
                              batch_size=global_batch, shuffle=True)
    val_loader = DataLoader(TextDataset(val_ids, val_mask, y_val),
                            batch_size=global_batch)
    test_loader = DataLoader(TextDataset(test_ids, test_mask, y_test),
                             batch_size=global_batch)

    # --- Build model ---
    bert_model = BertModel.from_pretrained(CONFIG["bert_name"])
    bert_model.eval()
    for p in bert_model.parameters():
        p.requires_grad = False

    model = HybridBertCNNBiLSTM(bert_model, num_classes, CONFIG["max_len"])
    if device_count >= 2:
        model = nn.DataParallel(model)
    model = model.to(device)

    # --- Optimizer & loss ---
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["learning_rate"],
    )
    loss_fn = nn.CrossEntropyLoss()

    # --- Logging ---
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_mbert_dualstream")
    log_dir = os.path.join(CONFIG["result_root"], "logs", run_name)
    os.makedirs(log_dir, exist_ok=True)
    best_model_path = os.path.join(CONFIG["result_root"], "checkpoints",
                                   f"{run_name}_best.pt")
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    if WANDB_AVAILABLE:
        wandb.init(project=CONFIG["wandb_project"], config=CONFIG, reinit=True)

    # --- Training loop with early stopping ---
    best_val_acc, patience_ctr, best_state = 0.0, 0, None
    for epoch in range(CONFIG["epochs"]):
        t_loss, t_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        v_loss, v_acc = validate(model, val_loader, loss_fn, device)

        writer.add_scalars("Loss", {"train": t_loss, "val": v_loss}, epoch)
        writer.add_scalars("Accuracy", {"train": t_acc, "val": v_acc}, epoch)
        if WANDB_AVAILABLE and wandb.run:
            wandb.log({"epoch": epoch + 1, "train_loss": t_loss, "train_accuracy": t_acc,
                        "val_loss": v_loss, "val_accuracy": v_acc})

        print(f"Epoch {epoch+1}/{CONFIG['epochs']} — "
              f"train_loss: {t_loss:.4f}  train_acc: {t_acc:.4f} — "
              f"val_loss: {v_loss:.4f}  val_acc: {v_acc:.4f}")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            patience_ctr = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, best_model_path)
            print(f"  -> Saved best model (val_acc={v_acc:.4f})")
        else:
            patience_ctr += 1
            if patience_ctr >= CONFIG["patience"]:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Restore best weights
    if best_state:
        model.load_state_dict(best_state)
        model.to(device)

    writer.close()
    print(f"\nTraining complete. Best checkpoint: {best_model_path}")

    # --- Test evaluation ---
    y_pred, y_true, test_acc = test_evaluate(model, test_loader, device, target_names)

    if WANDB_AVAILABLE and wandb.run:
        wandb.log({"test_accuracy": float(test_acc)})
        wandb.run.summary["confusion_matrix_text"] = np.array2string(
            confusion_matrix(y_true, y_pred)
        )

    # --- Save & package ---
    artifact_root = os.path.join(CONFIG["result_root"], "artifacts")
    os.makedirs(artifact_root, exist_ok=True)
    model_file = os.path.join(artifact_root, f"{run_name}_model.pt")
    torch.save(model.state_dict(), model_file)
    print(f"Saved model: {model_file}")

    pkg = os.path.join(artifact_root, f"{run_name}_package")
    os.makedirs(pkg, exist_ok=True)
    shutil.copy2(model_file, pkg)
    if os.path.exists(best_model_path):
        shutil.copy2(best_model_path, pkg)
    if os.path.exists(log_dir):
        dst_logs = os.path.join(pkg, "logs")
        if os.path.exists(dst_logs):
            shutil.rmtree(dst_logs)
        shutil.copytree(log_dir, dst_logs)

    zip_path = shutil.make_archive(
        os.path.join(artifact_root, f"{run_name}_model_best_and_logs"), "zip", pkg,
    )
    print(f"Zip ready for download: {zip_path}")

    if WANDB_AVAILABLE and wandb.run:
        art = wandb.Artifact("mbert_cnn_bilstm_artifacts", type="model")
        art.add_file(model_file)
        if os.path.exists(best_model_path):
            art.add_file(best_model_path)
        wandb.log_artifact(art)
        wandb.finish()
