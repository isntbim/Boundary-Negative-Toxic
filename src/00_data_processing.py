"""
non_transformer_data.py — Bilingual (EN-VI) Preprocessing & Vectorization Pipeline

This script implements a leakage-safe preprocessing workflow for bilingual text
classification (English and Vietnamese):
  1. Load pre-split CSV files (augmented_train, val, test for EN and VI).
  2. Language-specific cleaning and tokenization preserving negation words.
  3. TF-IDF vectorization (for SVM).
  4. Keras tokenization + padding (for BiLSTM / CNN-LSTM).
  5. Random baseline embedding matrix generation.
  6. FastText embedding matrix building (memory-efficient line-by-line streaming).
  7. Save all artifacts as .npy / .npz / .pkl / .json for downstream models.
"""

# =============================================================================
# Imports
# =============================================================================
import gzip
import json
import os
import pickle
import random
import re
import shutil
import string
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from underthesea import word_tokenize as vi_word_tokenize

# =============================================================================
# Configuration
# =============================================================================
CONFIG = {
    "seed": 42,
    "data_dir": "/kaggle/input/datasets/itsbim/new-dataset-4labels",
    # Output directories
    "svm_dir": "data-for_svm",
    "lstm_dir": "data_for_lstm",
    # TF-IDF
    "tfidf_max_features": 10000,
    # Keras tokenizer
    "num_words": 20000,
    "oov_token": "<OOV>",
    "max_len": 256,
    "padding": "post",
    "truncating": "post",
    # Embedding
    "embedding_dim": 300,
    # FastText
    "fasttext_en_gz_url": "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/"
                          "cc.en.300.vec.gz",
    "fasttext_vi_gz_url": "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/"
                          "cc.vi.300.vec.gz",
    "fasttext_working_dir": "/kaggle/working/fasttext",
    "fasttext_output_path": "/kaggle/working/embedding_matrix_fasttext.npy",
    # File config
    "file_config": {
        "train": [
            ("augmented_train_eng_data.csv", "en"),
            ("augmented_train_vi_data.csv", "vi"),
        ],
        "val": [
            ("val_eng_data.csv", "en"),
            ("val_vi_data.csv", "vi"),
        ],
        "test": [
            ("test_eng_data.csv", "en"),
            ("test_vi_data.csv", "vi"),
        ],
    },
}


# =============================================================================
# Reproducibility
# =============================================================================
def set_seed(seed: int = 42) -> None:
    """Set random seeds for numpy and the stdlib random module."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# =============================================================================
# Stopword / Negation Sets
# =============================================================================
# English
EN_NEGATIONS = {
    "not", "no", "never", "none", "n't", "cannot", "cant", "can't",
    "dont", "don't",
}
# Vietnamese
VI_NEGATIONS = {"không", "chưa", "chẳng"}

# Minimal Vietnamese stopword set (extend for your project)
VI_STOPWORDS = {
    "và", "là", "của", "cho", "với", "các", "một", "những", "được", "trong",
    "khi", "thì", "lại", "đã", "đang", "rằng", "này", "đó", "tại", "bởi",
    "vì", "cũng", "ra", "đến", "ở", "về", "từ", "theo", "như", "hay",
    "để", "nên", "rất", "quá", "hơn", "ít", "nữa", "mà", "nào", "ấy",
} - VI_NEGATIONS

PUNCT_TO_REMOVE = string.punctuation.replace("!", "").replace("?", "")
PUNCT_REGEX = f"[{re.escape(PUNCT_TO_REMOVE)}]"


# =============================================================================
# Data Loading
# =============================================================================
def ensure_language_column(df: pd.DataFrame, default_lang: str) -> pd.DataFrame:
    """Add or normalise the `language` column."""
    df = df.copy()
    if "language" not in df.columns:
        df["language"] = default_lang
    else:
        df["language"] = (
            df["language"].astype(str).str.strip()
            .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
            .fillna(default_lang).str.lower()
        )
    return df


def load_split(file_items: list, data_dir: str) -> pd.DataFrame:
    """Load and concatenate CSV pairs for a single split."""
    frames = []
    for filename, lang in file_items:
        path = Path(data_dir) / filename
        df = pd.read_csv(path)
        df = ensure_language_column(df, lang)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# =============================================================================
# Text Cleaning & Tokenization
# =============================================================================
def get_raw_text(row: pd.Series) -> str:
    """Extract the primary text content from a row."""
    title = row.get("title", "")
    for col in ["text", "content", "sentence", "news", "headline"]:
        if col in row and pd.notna(row[col]):
            main = str(row[col])
            if pd.notna(title) and str(title).strip():
                return f"{str(title)} {main}".strip()
            return main
    if pd.notna(title) and str(title).strip():
        return str(title)
    return ""


def clean_universal(text: str) -> str:
    """Apply language-agnostic cleaning: lowercase, remove URLs/HTML/mentions."""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(PUNCT_REGEX, " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_and_tokenize(row: pd.Series, en_stopwords: set) -> str:
    """Clean and tokenize based on language (EN vs VI)."""
    lang = str(row.get("language", "")).lower().strip()
    text = clean_universal(get_raw_text(row))

    if lang == "en":
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t in EN_NEGATIONS or t not in en_stopwords]
    elif lang == "vi":
        tokenized = vi_word_tokenize(text, format="text")
        tokens = tokenized.split()
        tokens = [t for t in tokens if t in VI_NEGATIONS or t not in VI_STOPWORDS]
    else:
        tokens = text.split()

    return " ".join(tokens)


# =============================================================================
# Label Extraction
# =============================================================================
def get_label_array(df: pd.DataFrame) -> np.ndarray:
    """Extract label column as numpy array."""
    for col in ["label", "labels", "target", "y"]:
        if col in df.columns:
            return df[col].to_numpy()
    raise KeyError("No label column found (expected: label, labels, target, y).")


# =============================================================================
# Artifact Saving
# =============================================================================
def save_svm_artifacts(svm_dir, X_train, X_val, X_test, y_train, y_val, y_test,
                       vectorizer, train_df, val_df, test_df):
    """Save TF-IDF sparse matrices, labels, and vectorizer for SVM."""
    os.makedirs(svm_dir, exist_ok=True)
    sparse.save_npz(f"{svm_dir}/X_train_tfidf.npz", X_train)
    sparse.save_npz(f"{svm_dir}/X_val_tfidf.npz", X_val)
    sparse.save_npz(f"{svm_dir}/X_test_tfidf.npz", X_test)
    np.save(f"{svm_dir}/y_train.npy", y_train)
    np.save(f"{svm_dir}/y_val.npy", y_val)
    np.save(f"{svm_dir}/y_test.npy", y_test)
    with open(f"{svm_dir}/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    train_df[["cleaned_text"]].to_csv(f"{svm_dir}/train_cleaned_text.csv", index=False)
    val_df[["cleaned_text"]].to_csv(f"{svm_dir}/val_cleaned_text.csv", index=False)
    test_df[["cleaned_text"]].to_csv(f"{svm_dir}/test_cleaned_text.csv", index=False)
    print(f"Saved SVM artifacts to: {svm_dir}")


def save_lstm_artifacts(lstm_dir, X_train, X_val, X_test, y_train, y_val, y_test,
                        keras_tok, cfg):
    """Save padded sequences, labels, and Keras tokenizer for LSTM-based models."""
    os.makedirs(lstm_dir, exist_ok=True)
    np.save(f"{lstm_dir}/X_train_seq.npy", X_train)
    np.save(f"{lstm_dir}/X_val_seq.npy", X_val)
    np.save(f"{lstm_dir}/X_test_seq.npy", X_test)
    np.save(f"{lstm_dir}/y_train.npy", y_train)
    np.save(f"{lstm_dir}/y_val.npy", y_val)
    np.save(f"{lstm_dir}/y_test.npy", y_test)
    with open(f"{lstm_dir}/keras_tokenizer.pkl", "wb") as f:
        pickle.dump(keras_tok, f)
    meta = {
        "max_len": cfg["max_len"],
        "num_words": cfg["num_words"],
        "oov_token": cfg["oov_token"],
        "train_size": int(len(y_train)),
        "val_size": int(len(y_val)),
        "test_size": int(len(y_test)),
    }
    with open(f"{lstm_dir}/meta.pkl", "wb") as f:
        pickle.dump(meta, f)
    print(f"Saved LSTM artifacts to: {lstm_dir}")


def save_cnn_bilstm_artifacts(cnn_dir, word2idx, idx2word, embedding_matrix,
                              vocab_size, cfg, en_stopwords):
    """Save CNN-BiLSTM-specific artifacts (vocab, embeddings, special tokens)."""
    os.makedirs(cnn_dir, exist_ok=True)

    np.save(f"{cnn_dir}/embedding_matrix.npy", embedding_matrix)
    with open(f"{cnn_dir}/word2idx.pkl", "wb") as f:
        pickle.dump(word2idx, f)
    with open(f"{cnn_dir}/idx2word.pkl", "wb") as f:
        pickle.dump(idx2word, f)
    with open(f"{cnn_dir}/word2idx.json", "w", encoding="utf-8") as f:
        json.dump(word2idx, f, ensure_ascii=False)
    with open(f"{cnn_dir}/idx2word.json", "w", encoding="utf-8") as f:
        json.dump(idx2word, f, ensure_ascii=False)

    metadata = {
        "vocab_size": int(vocab_size),
        "EMBEDDING_DIM": int(cfg["embedding_dim"]),
        "max_seq_length": int(cfg["max_len"]),
        "oov_token": cfg["oov_token"],
        "num_words": cfg["num_words"],
    }
    with open(f"{cnn_dir}/metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    special_tokens = {
        "negation_words": sorted(EN_NEGATIONS | VI_NEGATIONS),
        "leakage_words": [],
        "stop_words": sorted(en_stopwords | VI_STOPWORDS),
    }
    with open(f"{cnn_dir}/special_tokens.json", "w", encoding="utf-8") as f:
        json.dump(special_tokens, f, ensure_ascii=False, indent=2)

    print(f"Saved CNN-BiLSTM artifacts to: {cnn_dir}")


# =============================================================================
# FastText Embedding Builder (Memory-Efficient)
# =============================================================================
def download_and_extract(gz_url: str, out_path: Path) -> None:
    """Download .vec.gz and extract to .vec if not already present."""
    if out_path.exists():
        return
    gz = out_path.with_suffix(out_path.suffix + ".gz")
    print(f"[DOWNLOAD] {gz_url}")
    urllib.request.urlretrieve(gz_url, gz)
    with gzip.open(gz, "rb") as fin, open(out_path, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    gz.unlink(missing_ok=True)
    print(f"[DONE] {out_path}")


def load_fasttext_vectors(filepath: Path, word2idx: dict, emb_mat: np.ndarray,
                          filled: np.ndarray, emb_dim: int,
                          skip_filled: bool = True) -> dict:
    """Stream FastText .vec line-by-line and fill the embedding matrix."""
    matched, malformed, total = 0, 0, 0
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for lnum, line in enumerate(f, 1):
            total += 1
            line = line.rstrip("\n")
            if not line:
                continue
            if lnum == 1:
                parts = line.split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    continue
            parts = line.split()
            if len(parts) < emb_dim + 1:
                malformed += 1
                continue
            word = parts[0]
            idx = word2idx.get(word)
            if idx is None or idx <= 0 or idx >= emb_mat.shape[0]:
                continue
            if skip_filled and filled[idx]:
                continue
            try:
                vec = np.asarray(parts[1 : emb_dim + 1], dtype=np.float32)
            except ValueError:
                malformed += 1
                continue
            if vec.shape[0] != emb_dim:
                malformed += 1
                continue
            emb_mat[idx] = vec
            filled[idx] = True
            matched += 1
    return {"file": str(filepath), "lines": total, "matched": matched,
            "malformed": malformed}


def build_fasttext_embeddings(word2idx: dict, cfg: dict) -> np.ndarray:
    """Download FastText vectors and build the embedding matrix."""
    emb_dim = cfg["embedding_dim"]
    vocab_size = len(word2idx) + 1
    rng = np.random.default_rng(cfg["seed"])
    emb_mat = rng.normal(0.0, 0.6, (vocab_size, emb_dim)).astype(np.float32)
    emb_mat[0] = 0.0
    filled = np.zeros(vocab_size, dtype=bool)
    filled[0] = True

    work = Path(cfg["fasttext_working_dir"])
    work.mkdir(parents=True, exist_ok=True)

    en_path = work / "cc.en.300.vec"
    vi_path = work / "cc.vi.300.vec"
    download_and_extract(cfg["fasttext_en_gz_url"], en_path)
    download_and_extract(cfg["fasttext_vi_gz_url"], vi_path)

    print("Loading English FastText vectors...")
    print(load_fasttext_vectors(en_path, word2idx, emb_mat, filled, emb_dim))
    print("Loading Vietnamese FastText vectors...")
    print(load_fasttext_vectors(vi_path, word2idx, emb_mat, filled, emb_dim))

    out = Path(cfg["fasttext_output_path"])
    np.save(out, emb_mat)
    coverage = (int(filled.sum()) - 1) / vocab_size * 100
    print(f"Saved: {out}  |  Coverage: {coverage:.2f}%")
    return emb_mat


# =============================================================================
# Zip Utility
# =============================================================================
def zip_directory(src_dir: str, zip_path: str) -> None:
    """Recursively zip a directory."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(src_dir):
            for f in files:
                full = os.path.join(root, f)
                zf.write(full, arcname=os.path.relpath(full, start=src_dir))


# =============================================================================
# Main Pipeline
# =============================================================================
if __name__ == "__main__":
    set_seed(CONFIG["seed"])

    # --- NLTK resources ---
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    EN_STOPWORDS = set(stopwords.words("english")) - EN_NEGATIONS

    # --- Step 1: Load & shuffle ---
    fc = CONFIG["file_config"]
    train_df = load_split(fc["train"], CONFIG["data_dir"])
    val_df = load_split(fc["val"], CONFIG["data_dir"])
    test_df = load_split(fc["test"], CONFIG["data_dir"])
    train_df = train_df.sample(frac=1.0, random_state=CONFIG["seed"]).reset_index(
        drop=True
    )
    print(f"Loaded: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # --- Step 2: Clean & tokenize ---
    for df in [train_df, val_df, test_df]:
        df["cleaned_text"] = df.apply(
            lambda row: clean_and_tokenize(row, EN_STOPWORDS), axis=1
        )

    # --- Step 3: TF-IDF ---
    tfidf = TfidfVectorizer(max_features=CONFIG["tfidf_max_features"])
    X_train_tfidf = tfidf.fit_transform(train_df["cleaned_text"])
    X_val_tfidf = tfidf.transform(val_df["cleaned_text"])
    X_test_tfidf = tfidf.transform(test_df["cleaned_text"])
    print(f"TF-IDF shapes: {X_train_tfidf.shape}, {X_val_tfidf.shape}, "
          f"{X_test_tfidf.shape}")

    # --- Step 4: Keras tokenization + padding ---
    keras_tok = Tokenizer(num_words=CONFIG["num_words"], oov_token=CONFIG["oov_token"])
    keras_tok.fit_on_texts(train_df["cleaned_text"])

    X_train_seq = pad_sequences(
        keras_tok.texts_to_sequences(train_df["cleaned_text"]),
        maxlen=CONFIG["max_len"], padding=CONFIG["padding"],
        truncating=CONFIG["truncating"],
    )
    X_val_seq = pad_sequences(
        keras_tok.texts_to_sequences(val_df["cleaned_text"]),
        maxlen=CONFIG["max_len"], padding=CONFIG["padding"],
        truncating=CONFIG["truncating"],
    )
    X_test_seq = pad_sequences(
        keras_tok.texts_to_sequences(test_df["cleaned_text"]),
        maxlen=CONFIG["max_len"], padding=CONFIG["padding"],
        truncating=CONFIG["truncating"],
    )
    print(f"Sequence shapes: {X_train_seq.shape}, {X_val_seq.shape}, "
          f"{X_test_seq.shape}")

    # --- Labels ---
    y_train = get_label_array(train_df)
    y_val = get_label_array(val_df)
    y_test = get_label_array(test_df)

    # --- Save SVM artifacts ---
    save_svm_artifacts(
        CONFIG["svm_dir"], X_train_tfidf, X_val_tfidf, X_test_tfidf,
        y_train, y_val, y_test, tfidf, train_df, val_df, test_df,
    )

    # --- Save LSTM artifacts ---
    save_lstm_artifacts(
        CONFIG["lstm_dir"], X_train_seq, X_val_seq, X_test_seq,
        y_train, y_val, y_test, keras_tok, CONFIG,
    )

    # --- CNN-BiLSTM artifacts (baseline random embedding) ---
    word2idx = dict(keras_tok.word_index)
    idx2word = {idx: word for word, idx in word2idx.items()}
    vocab_size = min(CONFIG["num_words"], len(word2idx) + 1)

    emb_mat = np.random.normal(
        0.0, 0.05, (vocab_size, CONFIG["embedding_dim"])
    ).astype(np.float32)
    emb_mat[0] = 0.0

    cnn_dir = os.path.join(CONFIG["lstm_dir"], "cnn_bilstm_artifacts")
    save_cnn_bilstm_artifacts(cnn_dir, word2idx, idx2word, emb_mat,
                              vocab_size, CONFIG, EN_STOPWORDS)

    # --- Zip artifacts ---
    svm_zip = "/kaggle/working/data-for_svm.zip"
    lstm_zip = "/kaggle/working/data_for_lstm.zip"
    combined_zip = "/kaggle/working/preprocessed_artifacts.zip"

    if os.path.exists("/kaggle/working"):
        zip_directory(CONFIG["svm_dir"], svm_zip)
        zip_directory(CONFIG["lstm_dir"], lstm_zip)
        with zipfile.ZipFile(combined_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for folder in [CONFIG["svm_dir"], CONFIG["lstm_dir"]]:
                for root, _, files in os.walk(folder):
                    for fn in files:
                        full = os.path.join(root, fn)
                        zf.write(full, arcname=os.path.relpath(full))
        print(f"Zip files: {svm_zip}, {lstm_zip}, {combined_zip}")

    # --- FastText embedding matrix ---
    print("\n--- Building FastText Embedding Matrix ---")
    emb_fasttext = build_fasttext_embeddings(word2idx, CONFIG)

    print("\nPipeline complete. Artifacts ready for SVM, BiLSTM, and CNN-LSTM.")
