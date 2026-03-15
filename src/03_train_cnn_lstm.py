"""
CNN_LSTM.py — CNN-LSTM for 4-class Fake News Detection

Architecture: Embedding -> Conv1D -> MaxPooling1D -> LSTM -> Dropout -> Dense(softmax)
Uses precomputed word sequences and a pretrained embedding matrix.
Supports Weights & Biases (wandb) logging when available.
"""

# =============================================================================
# Imports
# =============================================================================
import os
import random
import zipfile

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, MaxPooling1D, LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, TensorBoard, ModelCheckpoint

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
    "data_dir": "/kaggle/input/datasets/itsbim/data-for-lstm",
    "output_dir": "/kaggle/working/cnnlstm_model",
    "batch_size": 32,
    "epochs": 30,
    "conv_filters": 128,
    "conv_kernel_size": 5,
    "pool_size": 4,
    "lstm_units": 128,
    "dropout": 0.5,
    "num_classes": 4,
    "patience": 5,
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
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


# =============================================================================
# Data Loading
# =============================================================================
def load_data(base_path: str):
    """Load precomputed sequence arrays, labels, and embedding matrix."""
    if not os.path.exists(base_path):
        raise FileNotFoundError(f"Directory '{base_path}' not found!")

    X_train = np.load(os.path.join(base_path, "X_train_seq.npy"))
    X_val = np.load(os.path.join(base_path, "X_val_seq.npy"))
    X_test = np.load(os.path.join(base_path, "X_test_seq.npy"))

    y_train = np.load(os.path.join(base_path, "y_train.npy"))
    y_val = np.load(os.path.join(base_path, "y_val.npy"))
    y_test = np.load(os.path.join(base_path, "y_test.npy"))

    embedding_matrix = np.load(os.path.join(base_path, "embedding_matrix.npy"))

    return X_train, X_val, X_test, y_train, y_val, y_test, embedding_matrix


# =============================================================================
# Model Definition
# =============================================================================
def build_cnn_lstm(vocab_size: int, embedding_dim: int, embedding_matrix,
                   cfg: dict):
    """
    Build a CNN-LSTM classifier.

    Structure: Embedding -> Conv1D -> MaxPooling1D -> LSTM -> Dropout -> Dense
    """
    model = Sequential([
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            weights=[embedding_matrix],
            trainable=True,
        ),
        Conv1D(filters=cfg["conv_filters"], kernel_size=cfg["conv_kernel_size"],
               activation="relu"),
        MaxPooling1D(pool_size=cfg["pool_size"]),
        LSTM(units=cfg["lstm_units"], return_sequences=False),
        Dropout(cfg["dropout"]),
        Dense(cfg["num_classes"], activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# =============================================================================
# Training
# =============================================================================
def train(model, X_train, y_train, X_val, y_val, class_weights, cfg):
    """Train the model with early stopping, checkpointing, and TensorBoard."""
    output_dir = cfg["output_dir"]
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    best_model_path = os.path.join(output_dir, "best_model.keras")

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=cfg["patience"],
                      restore_best_weights=True),
        TensorBoard(log_dir=logs_dir, histogram_freq=1),
        ModelCheckpoint(filepath=best_model_path, monitor="val_accuracy",
                        save_best_only=True, save_weights_only=False, verbose=1),
    ]

    # Optional wandb integration
    if WANDB_AVAILABLE:
        wandb.init(
            project=cfg["wandb_project"],
            config={
                "model": "CNN-LSTM",
                "batch_size": cfg["batch_size"],
                "epochs": cfg["epochs"],
                "optimizer": "adam",
                "loss": "sparse_categorical_crossentropy",
                "conv_filters": cfg["conv_filters"],
                "conv_kernel_size": cfg["conv_kernel_size"],
                "pool_size": cfg["pool_size"],
                "lstm_units": cfg["lstm_units"],
                "dropout": cfg["dropout"],
            },
            reinit=True,
        )
        callbacks.append(WandbMetricsLogger(log_freq="epoch"))

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=cfg["batch_size"],
        epochs=cfg["epochs"],
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    if WANDB_AVAILABLE and "val_accuracy" in history.history:
        wandb.log({"best_val_accuracy": float(max(history.history["val_accuracy"]))})

    return history, best_model_path, output_dir


# =============================================================================
# Evaluation
# =============================================================================
def evaluate(model, X_test, y_test):
    """Evaluate model on test set: accuracy, classification report, confusion matrix."""
    y_pred = np.argmax(model.predict(X_test), axis=1)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3])
    print("Confusion Matrix:")
    print(np.array2string(cm))

    test_acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {test_acc:.4f}")

    if WANDB_AVAILABLE and wandb.run is not None:
        wandb.log({"test_accuracy": float(test_acc)})
        wandb.log({
            "confusion_matrix": wandb.plot.confusion_matrix(
                probs=None,
                y_true=y_test.tolist(),
                preds=y_pred.tolist(),
                class_names=["0", "1", "2", "3"],
            )
        })


# =============================================================================
# Artifact Packaging
# =============================================================================
def package_artifacts(output_dir: str, best_model_path: str):
    """Zip logs and best model for Kaggle download."""
    zip_path = output_dir + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(output_dir):
            for f in files:
                full = os.path.join(root, f)
                zf.write(full, arcname=os.path.relpath(full, start=output_dir))
    print(f"Created zip file: {zip_path}")

    if WANDB_AVAILABLE and wandb.run is not None:
        artifact = wandb.Artifact("cnnlstm_model_artifacts", type="model")
        artifact.add_file(best_model_path, name="best_model.keras")
        wandb.log_artifact(artifact)
        wandb.finish()
        print("Logged model artifact to Weights & Biases.")


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    set_seed(CONFIG["seed"])

    # --- Load Data ---
    (X_train, X_val, X_test,
     y_train, y_val, y_test,
     embedding_matrix) = load_data(CONFIG["data_dir"])

    vocab_size, embedding_dim = embedding_matrix.shape

    # --- Class Weights ---
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

    # --- Build & Train ---
    model = build_cnn_lstm(vocab_size, embedding_dim, embedding_matrix, CONFIG)
    history, best_model_path, output_dir = train(
        model, X_train, y_train, X_val, y_val, class_weights, CONFIG,
    )

    # --- Evaluate ---
    evaluate(model, X_test, y_test)

    # --- Package ---
    package_artifacts(output_dir, best_model_path)
