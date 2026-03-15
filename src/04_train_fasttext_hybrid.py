"""
FasttextCNN_BiLSTM_VADER.py — Dual-Input FastText + CNN-BiLSTM + VADER (4-class)

Architecture (Multi-Input):
  Branch 1 (Text): FastText Embedding -> Conv1D -> MaxPool -> BiLSTM -> Dropout
  Branch 2 (Sentiment): VADER 4-dim -> Dense(16, relu)
  Fusion: Concatenate -> Dense(64) -> Dropout -> Dense(4, softmax)

Loads precomputed word sequences and builds VADER sentiment features on the fly.
Supports TensorBoard and optional Weights & Biases logging.
"""

# =============================================================================
# Imports
# =============================================================================
import os
import json
import random
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, MaxPooling1D, Bidirectional, LSTM,
    Dense, Dropout, Concatenate,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    import wandb
    from wandb.integration.keras import WandbMetricsLogger
    WANDB_AVAILABLE = True
except Exception:
    wandb = None
    WandbMetricsLogger = None
    WANDB_AVAILABLE = False

# =============================================================================
# Configuration
# =============================================================================
CONFIG = {
    "seed": 42,
    # Data paths
    "seq_data_dir": "/kaggle/input/datasets/itsbim/data-for-lstm",
    "raw_data_dir": "/kaggle/input/datasets/itsbim/new-dataset-4labels",
    "fasttext_emb_path": "/kaggle/input/datasets/itsbim/fasttext-embedding/"
                         "embedding_matrix_fasttext.npy",
    # Model hyperparameters
    "embedding_dim": 300,
    "conv_filters": 128,
    "conv_kernel_size": 5,
    "pool_size": 2,
    "bilstm_units": 64,
    "text_dropout": 0.5,
    "fusion_dense_units": 64,
    "fusion_dropout": 0.5,
    "vader_dense_units": 16,
    "num_classes": 4,
    # Training
    "learning_rate": 1e-3,
    "epochs": 20,
    "batch_size": 64,
    "patience": 3,
    # Labels
    "label_map": {0: "neutral", 1: "positive", 2: "negative", 3: "toxic"},
    "wandb_project": "DAT-detection-project",
}


# =============================================================================
# Reproducibility
# =============================================================================
def set_seed(seed: int = 42) -> None:
    """Set random seeds for numpy, stdlib random, and TensorFlow."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.random.set_seed(seed)


# =============================================================================
# Data Loading
# =============================================================================
def load_sequence_data(base_path: str):
    """Load precomputed sequences, labels, and vocabulary mappings."""
    bp = Path(base_path)
    if not bp.exists():
        raise FileNotFoundError(f"Directory '{bp}' not found.")

    X_train = np.load(bp / "X_train_seq.npy")
    X_val = np.load(bp / "X_val_seq.npy")
    X_test = np.load(bp / "X_test_seq.npy")

    y_train = np.load(bp / "y_train.npy")
    y_val = np.load(bp / "y_val.npy")
    y_test = np.load(bp / "y_test.npy")

    # Load vocabulary
    w2i_candidates = [bp / "word2idx.pkl", bp / "cnn_bilstm_artifacts" / "word2idx.pkl"]
    word2idx_path = next((p for p in w2i_candidates if p.exists()), None)
    if word2idx_path is None:
        raise FileNotFoundError("word2idx.pkl not found in expected locations.")
    with open(word2idx_path, "rb") as f:
        word2idx = pickle.load(f)

    return X_train, X_val, X_test, y_train, y_val, y_test, word2idx


def load_raw_dataframes(raw_dir: str):
    """Load EN + VI raw text dataframes for VADER feature extraction."""
    rd = Path(raw_dir)
    if not rd.exists():
        raise FileNotFoundError(f"Directory '{rd}' not found.")

    def _load_pair(split_prefix: str) -> pd.DataFrame:
        eng = pd.read_csv(rd / f"{split_prefix}_eng_data.csv")
        vi = pd.read_csv(rd / f"{split_prefix}_vi_data.csv")
        if "language" not in eng.columns:
            eng["language"] = "en"
        if "language" not in vi.columns:
            vi["language"] = "vi"
        return pd.concat([eng, vi], ignore_index=True)

    train_df = _load_pair("augmented_train")
    val_df = _load_pair("val")
    test_df = _load_pair("test")
    return train_df, val_df, test_df


# =============================================================================
# VADER Sentiment Features
# =============================================================================
def extract_vader_features(text_series: pd.Series) -> np.ndarray:
    """Compute VADER neg/neu/pos/compound scores for each text."""
    analyzer = SentimentIntensityAnalyzer()
    features = []
    for text in tqdm(text_series, desc="VADER"):
        text = str(text) if not pd.isna(text) else ""
        s = analyzer.polarity_scores(text)
        features.append([s["neg"], s["neu"], s["pos"], s["compound"]])
    return np.array(features, dtype=np.float32)


# =============================================================================
# Model Definition
# =============================================================================
def build_model(max_len: int, vocab_size: int, embedding_matrix, cfg: dict):
    """Build the multi-input FastText+CNN-BiLSTM+VADER model."""
    # Branch 1: Text
    text_input = Input(shape=(max_len,), name="text_input")
    x = Embedding(
        input_dim=vocab_size,
        output_dim=cfg["embedding_dim"],
        weights=[embedding_matrix],
        trainable=True,
        name="fasttext_embedding",
    )(text_input)
    x = Conv1D(cfg["conv_filters"], cfg["conv_kernel_size"],
               activation="relu", name="conv1d_text")(x)
    x = MaxPooling1D(pool_size=cfg["pool_size"], name="maxpool_text")(x)
    x = Bidirectional(LSTM(cfg["bilstm_units"]), name="bilstm_text")(x)
    text_feat = Dropout(cfg["text_dropout"], name="dropout_text")(x)

    # Branch 2: VADER sentiment scores
    vader_input = Input(shape=(4,), name="vader_input")
    vader_feat = Dense(cfg["vader_dense_units"], activation="relu",
                       name="dense_vader")(vader_input)

    # Fusion + Classification
    merged = Concatenate(name="fusion_concat")([text_feat, vader_feat])
    merged = Dense(cfg["fusion_dense_units"], activation="relu",
                   name="fusion_dense")(merged)
    merged = Dropout(cfg["fusion_dropout"], name="fusion_dropout")(merged)
    output = Dense(cfg["num_classes"], activation="softmax", name="classifier")(merged)

    model = Model(
        inputs=[text_input, vader_input],
        outputs=output,
        name="FastText_CNN_BiLSTM_VADER_4class",
    )
    return model


# =============================================================================
# Sequence Alignment
# =============================================================================
def align_sequences(X: np.ndarray, target_len: int) -> np.ndarray:
    """Pad or truncate sequences to match model's expected input length."""
    cur = X.shape[1]
    if cur == target_len:
        return X
    if cur > target_len:
        return X[:, -target_len:]
    return np.pad(X, ((0, 0), (target_len - cur, 0)), constant_values=0)


# =============================================================================
# Inference Utility
# =============================================================================
def predict_single(text: str, model, word2idx: dict, max_len: int,
                   label_map: dict) -> dict:
    """Run inference on a single text string."""
    # Text -> sequence
    tokens = str(text).lower().split()
    indices = [word2idx.get(t, 0) for t in tokens]
    if len(indices) > max_len:
        indices = indices[-max_len:]
    if len(indices) < max_len:
        indices = [0] * (max_len - len(indices)) + indices
    x_text = np.array([indices], dtype=np.int32)

    # VADER features
    analyzer = SentimentIntensityAnalyzer()
    s = analyzer.polarity_scores(str(text))
    x_vader = np.array([[s["neg"], s["neu"], s["pos"], s["compound"]]],
                       dtype=np.float32)

    probs = model.predict([x_text, x_vader], verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    return {
        "pred_label": label_map.get(pred_idx, str(pred_idx)),
        "confidence": float(np.max(probs)) * 100.0,
        "probabilities": probs.tolist(),
    }


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    set_seed(CONFIG["seed"])

    # --- GPU setup ---
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    print(f"Available GPUs: {gpus}")

    # --- Load sequence data & vocabulary ---
    (X_train, X_val, X_test,
     y_train, y_val, y_test, word2idx) = load_sequence_data(CONFIG["seq_data_dir"])

    # --- Load FastText embedding matrix ---
    embedding_matrix = np.load(CONFIG["fasttext_emb_path"]).astype(np.float32)
    assert embedding_matrix.shape[1] == CONFIG["embedding_dim"], \
        f"Expected dim={CONFIG['embedding_dim']}, got {embedding_matrix.shape[1]}"
    vocab_size = embedding_matrix.shape[0]
    max_len = X_train.shape[1]

    # --- Load raw dataframes for VADER ---
    train_df, val_df, test_df = load_raw_dataframes(CONFIG["raw_data_dir"])
    text_col = "content" if "content" in train_df.columns else train_df.columns[0]

    X_train_vader = extract_vader_features(train_df[text_col])
    X_val_vader = extract_vader_features(val_df[text_col])
    X_test_vader = extract_vader_features(test_df[text_col])

    # --- Build model ---
    model = build_model(max_len, vocab_size, embedding_matrix, CONFIG)
    model.compile(
        optimizer=Adam(learning_rate=CONFIG["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # --- Align sequences ---
    target_len = int(model.input_shape[0][1])
    X_train_seq = align_sequences(X_train, target_len)
    X_val_seq = align_sequences(X_val, target_len)
    X_test_seq = align_sequences(X_test, target_len)

    X_train_vader = X_train_vader[:len(y_train)]
    X_val_vader = X_val_vader[:len(y_val)]
    X_test_vader = X_test_vader[:len(y_test)]

    # --- Class weights ---
    classes = np.unique(y_train)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, cw)}

    # --- Callbacks ---
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S") + \
               "_fasttext_cnn_bilstm_vader_4class"
    log_dir = f"logs/{run_name}"
    best_model_path = "best_fasttext_cnn_bilstm_vader_4class.keras"

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=CONFIG["patience"],
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(best_model_path, monitor="val_loss",
                        save_best_only=True, verbose=1),
        TensorBoard(log_dir=log_dir, histogram_freq=1, write_graph=True),
    ]

    if WANDB_AVAILABLE:
        wandb.init(
            project=CONFIG["wandb_project"],
            config={k: v for k, v in CONFIG.items() if k != "label_map"},
            reinit=True,
        )
        callbacks.append(WandbMetricsLogger(log_freq="epoch"))

    # --- Train ---
    t0 = time.time()
    history = model.fit(
        x=[X_train_seq, X_train_vader],
        y=y_train,
        validation_data=([X_val_seq, X_val_vader], y_val),
        epochs=CONFIG["epochs"],
        batch_size=CONFIG["batch_size"],
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1,
    )
    elapsed = time.time() - t0
    print(f"\nTraining complete in {elapsed:.2f}s")
    print(f"Best val_accuracy: "
          f"{max(history.history.get('val_accuracy', [0])):.4f}")

    # --- Evaluate on test set ---
    y_pred_prob = model.predict([X_test_seq, X_test_vader], verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)

    target_names = [CONFIG["label_map"][i] for i in range(CONFIG["num_classes"])]

    test_acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {test_acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names, digits=4))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(np.array2string(cm))

    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0,
    )
    print(f"\nPrecision (macro): {prec_m:.4f}")
    print(f"Recall (macro):    {rec_m:.4f}")
    print(f"F1 (macro):        {f1_m:.4f}")

    if WANDB_AVAILABLE and wandb.run is not None:
        wandb.log({"test_accuracy": float(test_acc)})
        wandb.run.summary["confusion_matrix_text"] = np.array2string(cm)
        wandb.log({
            "confusion_matrix": wandb.plot.confusion_matrix(
                probs=None, y_true=y_test.tolist(), preds=y_pred.tolist(),
                class_names=target_names,
            )
        })

    # --- Save deployment config ---
    deployment_config = {
        "model_path": best_model_path,
        "max_sequence_length": int(target_len),
        "vocabulary_size": int(vocab_size),
        "embedding_dim": int(CONFIG["embedding_dim"]),
        "sentiment_feature_dim": 4,
        "labels": CONFIG["label_map"],
        "test_accuracy": float(test_acc),
        "precision_macro": float(prec_m),
        "recall_macro": float(rec_m),
        "f1_macro": float(f1_m),
    }
    with open("deployment_config.json", "w", encoding="utf-8") as f:
        json.dump(deployment_config, f, indent=2, ensure_ascii=False)
    print("\nDeployment config saved to deployment_config.json")

    # --- Package & optional W&B artifact ---
    zip_path = "vadercnnbilstm_selected.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        if os.path.exists(best_model_path):
            zf.write(best_model_path)
        if os.path.exists(log_dir):
            for root, _, files in os.walk(log_dir):
                for fn in files:
                    full = os.path.join(root, fn)
                    zf.write(full, arcname=os.path.relpath(full))
    print(f"Zip ready: {zip_path}")

    if WANDB_AVAILABLE and wandb.run is not None:
        art = wandb.Artifact("fasttext_cnn_bilstm_vader_artifacts", type="model")
        if os.path.exists(best_model_path):
            art.add_file(best_model_path)
        wandb.log_artifact(art)
        wandb.finish()
        print("Logged to Weights & Biases.")
