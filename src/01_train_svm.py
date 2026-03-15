"""
SVM.py — LinearSVC on Precomputed TF-IDF Features (4-class Fake News Detection)

This script trains a LinearSVC classifier using precomputed TF-IDF features
and evaluates performance with accuracy, classification report, and confusion matrix.
"""

# =============================================================================
# Imports
# =============================================================================
import os
import random

import numpy as np
import scipy.sparse as sp
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# Configuration
# =============================================================================
CONFIG = {
    "seed": 42,
    # Primary expected Kaggle dataset folder name
    "data_dir": "/kaggle/input/datasets/itsbim/data-for-svm",
    # Fallback if the dataset folder name differs on Kaggle
    "data_dir_fallback": "/kaggle/input/data-for_svm",
    "class_labels": [0, 1, 2, 3],
    "confusion_matrix_figsize": (7, 6),
}


# =============================================================================
# Reproducibility
# =============================================================================
def set_seed(seed: int = 42) -> None:
    """Set random seeds for numpy and the stdlib random module."""
    random.seed(seed)
    np.random.seed(seed)


# =============================================================================
# Data Loading
# =============================================================================
def resolve_data_dir(primary: str, fallback: str) -> str:
    """Return the first existing data directory path."""
    if os.path.exists(primary):
        return primary
    if os.path.exists(fallback):
        return fallback
    raise FileNotFoundError(
        f"No data directory found. Checked: {primary}, {fallback}"
    )


def load_data(data_dir: str):
    """Load precomputed TF-IDF sparse matrices and label arrays."""
    X_train = sp.load_npz(os.path.join(data_dir, "X_train_tfidf.npz"))
    X_test = sp.load_npz(os.path.join(data_dir, "X_test_tfidf.npz"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    return X_train, X_test, y_train, y_test


# =============================================================================
# Training
# =============================================================================
def train_svm(X_train, y_train):
    """Train a LinearSVC model and return it."""
    model = LinearSVC()
    model.fit(X_train, y_train)
    return model


# =============================================================================
# Evaluation
# =============================================================================
def evaluate(model, X_test, y_test, class_labels, figsize=(7, 6)):
    """Print accuracy, classification report, and save confusion matrix plot."""
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix — LinearSVC (Precomputed TF-IDF)")
    plt.tight_layout()
    plt.savefig("svm_confusion_matrix.png", dpi=150)
    print("Confusion matrix saved to svm_confusion_matrix.png")


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    set_seed(CONFIG["seed"])

    data_dir = resolve_data_dir(CONFIG["data_dir"], CONFIG["data_dir_fallback"])
    print(f"Using DATA_DIR: {data_dir}")

    X_train, X_test, y_train, y_test = load_data(data_dir)
    model = train_svm(X_train, y_train)
    evaluate(model, X_test, y_test, CONFIG["class_labels"], CONFIG["confusion_matrix_figsize"])
