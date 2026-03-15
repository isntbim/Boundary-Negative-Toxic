# Bilingual Fake News Detection — DAT Detection Project

Multi-model benchmark for **4-class bilingual (English–Vietnamese) fake news detection**, comparing classical ML, deep learning, and transformer-based approaches.

## Labels

| ID | Class |
|----|----------|
| 0 | Neutral |
| 1 | Positive |
| 2 | Negative |
| 3 | Toxic |

## Project Structure

```
.
├── README.md
├── requirements.txt
├── data/                          # Raw bilingual CSV datasets
│   ├── augmented_train_combined.csv
│   ├── val_eng_data.csv
│   ├── val_vi_data.csv
│   ├── test_eng_data.csv
│   └── test_vi_data.csv
├── src/                           # Production-ready training scripts
│   ├── 00_data_processing.py      # Bilingual preprocessing & vectorization
│   ├── 01_train_svm.py            # LinearSVC on TF-IDF
│   ├── 02_train_bilstm.py         # Bidirectional LSTM (Keras)
│   ├── 03_train_cnn_lstm.py       # CNN-LSTM hybrid (Keras)
│   ├── 04_train_fasttext_hybrid.py# FastText + CNN-BiLSTM + VADER (TF)
│   ├── 06_train_bert_hybrid.py    # mBERT + dual-stream CNN-BiLSTM (PyTorch)
│   └── 07_train_mroberta.py       # mBERT fine-tuning via HF Trainer (PyTorch)
└── logs_and_results/
    ├── classification_reports.txt  # All test-set classification reports
    ├── confusion_matrices/         # Saved confusion matrix heatmaps (.png)
    └── training_logs/              # TensorBoard logs per model
        ├── bilstm/
        ├── cnn_lstm/
        ├── fasttext_hybrid/
        ├── mbert_hybrid/
        └── mbert/
```

## Results Summary

| Model | Accuracy | F1 (macro) | F1 (weighted) |
|---|:---:|:---:|:---:|
| **mRoBERTa (Proposed)** | **0.7394** | **0.7602** | **0.7414** |
| BertwCNN-BiLSTM | 0.6949 | 0.6904 | 0.6907 |
| FastText+CNN-BiLSTM+VADER | 0.6787 | 0.6803 | 0.6833 |
| BiLSTM | 0.6723 | 0.6679 | 0.6775 |
| SVM | 0.6719 | 0.6591 | 0.6713 |
| CNN-LSTM | 0.6642 | 0.6675 | 0.6674 |

> Full per-class metrics are in `logs_and_results/classification_reports.txt`.  
> Confusion matrix heatmaps are in `logs_and_results/confusion_matrices/`.

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Preprocessing (generates TF-IDF + sequence artifacts)

```bash
python src/00_data_processing.py
```

### 3. Train a model

```bash
# Classical ML
python src/01_train_svm.py

# Deep Learning (Keras)
python src/02_train_bilstm.py
python src/03_train_cnn_lstm.py
python src/04_train_fasttext_hybrid.py

# Transformers (PyTorch — requires GPU)
python src/06_train_bert_hybrid.py
python src/07_train_mroberta.py
```

### 4. Monitor training

```bash
tensorboard --logdir logs_and_results/training_logs
```

## Design Principles

All scripts follow strict software engineering guidelines:

- **`CONFIG` dict** — all hyperparameters in one place at the top of each file.
- **`set_seed()`** — deterministic reproducibility (numpy, random, torch/tf).
- **`if __name__ == "__main__":`** — safe for import and standalone execution.
- **No EDA clutter** — only training progress and final evaluation metrics are printed.
- **Optional W&B logging** — gracefully degrades if `wandb` is not installed.

## Tech Stack

| Component | Libraries |
|---|---|
| Classical ML | scikit-learn, scipy |
| Deep Learning | TensorFlow/Keras, PyTorch |
| Transformers | HuggingFace transformers |
| NLP | NLTK, underthesea, vaderSentiment |
| Experiment Tracking | TensorBoard, Weights & Biases |
