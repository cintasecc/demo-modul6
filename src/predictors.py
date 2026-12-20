"""
predictors.py
Load model (cached) & inferensi untuk 3 model wajib Modul 6.

- Citra  : ResNet101  -> TensorFlow (Keras 3). preprocess ADA DI DALAM model.
- Teks   : BERT        -> PyTorch (dikonversi dari TF di Colab).
- Tabular: TabNet       -> PyTorch (pytorch-tabnet) + scaler + label-encoder.
"""
import os
import json

# transformers: pakai PyTorch, abaikan TensorFlow (ResNet dimuat lewat TF langsung).
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

# cegah inferensi TF pertama nge-hang/lambat di CPU (oneDNN), set sebelum import tensorflow
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import streamlit as st

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

RESNET_SAVEDMODEL = os.path.join(MODELS_DIR, "resnet_savedmodel")
BERT_DIR = os.path.join(MODELS_DIR, "bert_sentiment")

TAB_MODEL = os.path.join(MODELS_DIR, "tabular_tabnet.zip")
TAB_SCALER = os.path.join(MODELS_DIR, "tab_scaler.pkl")
TAB_ENCODERS = os.path.join(MODELS_DIR, "tab_encoders.pkl")
TAB_META = os.path.join(MODELS_DIR, "tab_meta.json")

PENGUIN_MODEL = os.path.join(MODELS_DIR, "penguins_model.pkl")
PENGUIN_SCALER = os.path.join(MODELS_DIR, "penguins_scaler.pkl")
PENGUIN_META = os.path.join(MODELS_DIR, "penguins_meta.json")

# ---------------------------------------------------------------------------
# Labels — sesuai urutan training di notebook.
# ---------------------------------------------------------------------------
IMAGE_CLASSES = ["paper", "rock", "scissors"]          # train_ds.class_names (alfabetis)
SENTIMENT_CLASSES = ["negative", "neutral", "positive"]  # label2id {neg:0, neu:1, pos:2}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_probs(x):
    """Distribusi (ResNet softmax) -> apa adanya; logit (BERT) -> softmax."""
    x = np.asarray(x, dtype="float64").ravel()
    if np.all(x >= 0) and abs(float(x.sum()) - 1.0) < 1e-3:
        return x
    e = np.exp(x - x.max())
    return e / e.sum()


def image_model_available():
    return os.path.exists(os.path.join(RESNET_SAVEDMODEL, "saved_model.pb"))


def sentiment_model_available():
    return os.path.isdir(BERT_DIR) and len(os.listdir(BERT_DIR)) > 0


def tabular_model_available():
    return all(os.path.exists(p) for p in [TAB_MODEL, TAB_SCALER, TAB_ENCODERS, TAB_META])


def penguin_model_available():
    return all(os.path.exists(p) for p in [PENGUIN_MODEL, PENGUIN_SCALER, PENGUIN_META])


# ---------------------------------------------------------------------------
# CITRA — ResNet101 (TensorFlow / Keras 3)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model ResNet101...")
def load_image_model():
    import tensorflow as tf
    return tf.saved_model.load(RESNET_SAVEDMODEL)


def predict_image(model, pil_image):
    """Kembalikan (label, probs). preprocess sudah di dalam model (input mentah 0-255)."""
    import tensorflow as tf
    img = pil_image.convert("RGB").resize((224, 224))
    arr = np.array(img).astype("float32")[None]
    raw = np.array(model.serve(tf.constant(arr))[0])
    probs = _to_probs(raw)
    return IMAGE_CLASSES[int(np.argmax(probs))], probs


# ---------------------------------------------------------------------------
# TEKS — BERT (PyTorch)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model BERT...")
def load_sentiment_model():
    from transformers import BertForSequenceClassification, BertTokenizerFast
    model = BertForSequenceClassification.from_pretrained(BERT_DIR)
    model.eval()
    tokenizer = BertTokenizerFast.from_pretrained(BERT_DIR)
    return model, tokenizer


def predict_sentiment(model, tokenizer, text):
    import torch
    enc = tokenizer(text, truncation=True, padding="max_length",
                    max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits[0].numpy()
    probs = _to_probs(logits)
    return SENTIMENT_CLASSES[int(np.argmax(probs))], probs


def predict_sentiment_batch(model, tokenizer, texts, batch_size=16):
    import torch
    results = []
    texts = [str(t) for t in texts]
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = tokenizer(chunk, truncation=True, padding="max_length",
                        max_length=128, return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits.numpy()
        for row in logits:
            probs = _to_probs(row)
            results.append((SENTIMENT_CLASSES[int(np.argmax(probs))], probs))
    return results


# ---------------------------------------------------------------------------
# TABULAR — TabNet (PyTorch) + scaler + label-encoders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model TabNet...")
def load_tabular_model():
    import joblib
    from pytorch_tabnet.tab_model import TabNetClassifier
    with open(TAB_META) as f:
        meta = json.load(f)
    clf = TabNetClassifier()
    clf.load_model(TAB_MODEL)
    scaler = joblib.load(TAB_SCALER)
    encoders = joblib.load(TAB_ENCODERS)
    return clf, scaler, encoders, meta


def predict_tabular(bundle, raw_inputs):
    """raw_inputs: dict {nama_fitur: nilai mentah} (string utk kategorikal, angka utk numerik).
    Preprocessing direplikasi persis seperti training: log1p -> label-encode -> scale numerik."""
    clf, scaler, encoders, meta = bundle
    features = meta["features"]
    cat_cols = meta["cat_cols"]
    num_idxs = meta["num_idxs"]
    log_cols = meta["log_cols"]

    row = []
    for f in features:
        v = raw_inputs[f]
        if f in cat_cols:
            le = encoders[f]
            s = str(v)
            if s in le.classes_:
                code = int(le.transform([s])[0])
            elif "Unknown" in le.classes_:
                code = int(le.transform(["Unknown"])[0])
            else:
                code = 0
            row.append(float(code))
        else:
            val = float(v)
            if f in log_cols:
                val = float(np.log1p(val))
            row.append(val)

    X = np.array(row, dtype="float32").reshape(1, -1)
    X[:, num_idxs] = scaler.transform(X[:, num_idxs])   # scale numerik saja
    proba = clf.predict_proba(X)[0]
    return meta["classes"][int(np.argmax(proba))], proba


# ---------------------------------------------------------------------------
# PENGUIN — model tambahan (sklearn RandomForest + StandardScaler)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model Penguin...")
def load_penguin_model():
    import joblib
    with open(PENGUIN_META) as f:
        meta = json.load(f)
    model = joblib.load(PENGUIN_MODEL)
    scaler = joblib.load(PENGUIN_SCALER)
    return model, scaler, meta


def predict_penguin(bundle, feature_values):
    """feature_values: list angka sesuai urutan meta['features']."""
    model, scaler, meta = bundle
    X = np.array(feature_values, dtype="float64").reshape(1, -1)
    X = scaler.transform(X)
    proba = model.predict_proba(X)[0]
    return meta["classes"][int(np.argmax(proba))], proba
