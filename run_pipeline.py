"""
Guilt detection pipeline for Hungarian and English text data.

Stages:
  1. Load Excel/CSV input (must contain 'text' column).
  2. Assign unique text_id (e.g. HU_FB_2026_election_0001).
  3. Sentence-segment each text (sentence_id = text_id + '_0000').
  4. Emotion classification (xlm-roberta-large-pooled-emotions6, multilingual).
  5. For sentences labeled 'Anger', run a language-specific guilt classifier.
  6. Save enriched DataFrame as <input>_predicted.xlsx.

Exposes both a CLI (python run_pipeline.py input.xlsx) and reusable
functions used by app.py (Gradio UI).
"""

from __future__ import annotations

import os
import re
import sys
import argparse
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
from tqdm import tqdm

# Allow CPU fallback for operators not yet implemented on Apple MPS.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_ID_PREFIX_HU = "HU_FB_2026_election"
DEFAULT_ID_PREFIX_EN = "EN_FB_2026_election"
TEXT_ID_WIDTH = 4
SENTENCE_ID_WIDTH = 4

EMOTION_MODEL = "poltextlab/xlm-roberta-large-pooled-emotions6"
BASE_TOKENIZER = "xlm-roberta-large"   # workaround: tokenizer in the emotion repo is incomplete

GUILT_MODELS = {
    "hu": "ringorsolya/guilt-classifier-v2",
    "en": "ringorsolya/guilt-classifier-en",
}

EMOTION_LABELS = ["Anger", "Fear", "Disgust", "Sadness", "Joy", "None of them"]
ANGER_LABEL = "Anger"


# ---------------------------------------------------------------------------
# Device selection (CUDA > MPS > CPU)
# ---------------------------------------------------------------------------

def _pick_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Model loading (lazy + cached)
# ---------------------------------------------------------------------------

_cache: Dict[str, Tuple[object, object, object]] = {}


def _load_model(repo_id: str, tokenizer_source: Optional[str] = None):
    """Load a (tokenizer, model, device) triple; cached by repo_id."""
    if repo_id in _cache:
        return _cache[repo_id]

    import torch  # noqa: F401
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    device = _pick_device()
    tok_src = tokenizer_source or repo_id
    tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(repo_id).to(device).eval()
    _cache[repo_id] = (tokenizer, model, device)
    return tokenizer, model, device


def get_emotion_model():
    return _load_model(EMOTION_MODEL, tokenizer_source=BASE_TOKENIZER)


def get_guilt_model(language: str = "hu"):
    language = language.lower()
    if language not in GUILT_MODELS:
        raise ValueError(f"Unsupported language '{language}'. Choose from: {list(GUILT_MODELS)}")
    return _load_model(GUILT_MODELS[language])


# ---------------------------------------------------------------------------
# Sentence segmentation
# ---------------------------------------------------------------------------

_ABBREVS_HU = {"pl.", "dr.", "stb.", "ún.", "kb.", "ill.", "pl", "dr", "stb"}
_SENTENCE_END = re.compile(r"(?<=[\.\!\?])\s+(?=[A-ZÁÉÍÓÖŐÚÜŰ])")
_DATE_LIKE = re.compile(r"\d{4}\.\d{1,2}\.\d{1,2}")


def split_sentences(text: str) -> List[str]:
    """Lightweight sentence splitter that handles Hungarian abbreviations and dates."""
    if not isinstance(text, str):
        return []
    text = text.strip()
    if not text:
        return []

    # Protect dates like 2026.01.15 by temporarily replacing the dots.
    placeholders: Dict[str, str] = {}
    def _protect(match: re.Match) -> str:
        key = f"__DATE{len(placeholders)}__"
        placeholders[key] = match.group(0)
        return key
    protected = _DATE_LIKE.sub(_protect, text)

    # Protect known abbreviations.
    for abbr in _ABBREVS_HU:
        protected = protected.replace(abbr, abbr.replace(".", "\u2024"))

    parts = _SENTENCE_END.split(protected)

    # Restore.
    restored: List[str] = []
    for p in parts:
        for abbr in _ABBREVS_HU:
            p = p.replace(abbr.replace(".", "\u2024"), abbr)
        for k, v in placeholders.items():
            p = p.replace(k, v)
        p = p.strip()
        if p:
            restored.append(p)
    return restored


# ---------------------------------------------------------------------------
# ID helpers
# ---------------------------------------------------------------------------

def make_text_id(prefix: str, index_1based: int) -> str:
    return f"{prefix}_{index_1based:0{TEXT_ID_WIDTH}d}"


def make_sentence_id(text_id: str, sentence_index_0based: int) -> str:
    return f"{text_id}_{sentence_index_0based:0{SENTENCE_ID_WIDTH}d}"


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _softmax_or_sigmoid(logits, multi_label: bool):
    import torch
    if multi_label:
        return torch.sigmoid(logits)
    return torch.softmax(logits, dim=-1)


def _batched_predict_emotion(sentences: List[str], batch_size: int = 32,
                             progress_callback: Optional[Callable] = None) -> Tuple[List[str], List[List[float]]]:
    """Return (predicted_labels, per-label probabilities) for each sentence."""
    import torch
    tokenizer, model, device = get_emotion_model()
    labels = list(model.config.id2label.values()) if model.config.id2label else EMOTION_LABELS
    multi_label = getattr(model.config, "problem_type", None) == "multi_label_classification"

    preds: List[str] = []
    probs_all: List[List[float]] = []

    total = len(sentences)
    for start in range(0, total, batch_size):
        batch = sentences[start:start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        probs = _softmax_or_sigmoid(logits, multi_label).cpu().tolist()
        for p in probs:
            idx = int(max(range(len(p)), key=lambda i: p[i]))
            preds.append(labels[idx])
            probs_all.append(p)
        if progress_callback:
            progress_callback("emotion", min(start + batch_size, total), total,
                              f"Emotion {min(start + batch_size, total)}/{total}")
    return preds, probs_all


def _batched_predict_guilt(sentences: List[str], language: str, batch_size: int = 32,
                           progress_callback: Optional[Callable] = None
                           ) -> Tuple[List[int], List[float]]:
    """Return (labels, probabilities-of-positive-class) for each sentence."""
    import torch
    tokenizer, model, device = get_guilt_model(language)
    preds: List[int] = []
    probs: List[float] = []
    total = len(sentences)
    if total == 0:
        return preds, probs
    for start in range(0, total, batch_size):
        batch = sentences[start:start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        p = torch.softmax(logits, dim=-1).cpu().tolist()
        pred = [int(max(range(len(row)), key=lambda i: row[i])) for row in p]
        preds.extend(pred)
        # probability of the positive (guilt=1) class
        probs.extend(float(row[1]) if len(row) > 1 else float(row[0]) for row in p)
        if progress_callback:
            progress_callback("guilt", min(start + batch_size, total), total,
                              f"Guilt {min(start + batch_size, total)}/{total}")
    return preds, probs


# ---------------------------------------------------------------------------
# Public single-sentence API (used by UI test tab)
# ---------------------------------------------------------------------------

def predict_emotion(sentence: str) -> Dict[str, float]:
    """Return {label: probability} for one sentence."""
    import torch
    tokenizer, model, device = get_emotion_model()
    labels = list(model.config.id2label.values()) if model.config.id2label else EMOTION_LABELS
    multi_label = getattr(model.config, "problem_type", None) == "multi_label_classification"
    enc = tokenizer([sentence], return_tensors="pt", padding=True, truncation=True, max_length=512)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
    probs = _softmax_or_sigmoid(logits, multi_label).cpu().tolist()[0]
    return {labels[i]: float(probs[i]) for i in range(len(labels))}


def predict_guilt(sentence: str, language: str = "hu") -> int:
    """Return 0 or 1 for one sentence, using the language-specific guilt model.

    Kept for backwards compatibility; call ``predict_guilt_with_prob`` to also
    obtain the probability of the positive class.
    """
    label, _ = predict_guilt_with_prob(sentence, language=language)
    return label


def predict_guilt_with_prob(sentence: str, language: str = "hu") -> Tuple[int, float]:
    """Return (label 0/1, probability-of-guilt) for one sentence."""
    import torch
    tokenizer, model, device = get_guilt_model(language)
    enc = tokenizer([sentence], return_tensors="pt", padding=True, truncation=True, max_length=512)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
    probs = torch.softmax(logits, dim=-1).cpu().tolist()[0]
    label = int(max(range(len(probs)), key=lambda i: probs[i]))
    pos_prob = float(probs[1]) if len(probs) > 1 else float(probs[0])
    return label, pos_prob


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------

def run_pipeline_with_progress(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    language: str = "hu",
    id_prefix: Optional[str] = None,
    batch_size: int = 32,
    progress_callback: Optional[Callable] = None,
) -> Path:
    """Full pipeline. Returns the path to the saved *_predicted.xlsx file."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    language = language.lower()
    if id_prefix is None or not id_prefix.strip():
        id_prefix = DEFAULT_ID_PREFIX_HU if language == "hu" else DEFAULT_ID_PREFIX_EN
    id_prefix = id_prefix.strip()

    if progress_callback:
        progress_callback("loading", 0, 1, f"Loading {input_path.name}")

    # --- Load ---
    if input_path.suffix.lower() == ".csv":
        df = pd.read_csv(input_path)
    else:
        df = pd.read_excel(input_path)
    if "text" not in df.columns:
        raise ValueError("Input file must contain a 'text' column.")
    df = df.reset_index(drop=True).copy()

    # --- Assign text_id ---
    df["text_id"] = [make_text_id(id_prefix, i + 1) for i in range(len(df))]

    if progress_callback:
        progress_callback("loading", 1, 1, f"Loaded {len(df)} texts")
        progress_callback("splitting", 0, len(df), "Splitting into sentences")

    # --- Split into sentences ---
    rows = []
    for _, row in df.iterrows():
        sentences = split_sentences(str(row["text"]))
        if not sentences:
            sentences = [""]
        for s_idx, s in enumerate(sentences):
            new_row = row.to_dict()
            new_row["sentence_id"] = make_sentence_id(row["text_id"], s_idx)
            new_row["sentence"] = s
            rows.append(new_row)
    sent_df = pd.DataFrame(rows)

    if progress_callback:
        progress_callback("splitting", len(df), len(df), f"{len(sent_df)} sentences")

    # --- Emotion inference ---
    sentences = sent_df["sentence"].fillna("").astype(str).tolist()
    emo_labels, emo_probs = _batched_predict_emotion(sentences, batch_size=batch_size,
                                                     progress_callback=progress_callback)
    sent_df["prediction_name"] = emo_labels

    # Optional: per-class probabilities as separate columns
    label_names = list(get_emotion_model()[1].config.id2label.values())
    for i, lbl in enumerate(label_names):
        sent_df[f"p_{lbl}"] = [row[i] for row in emo_probs]

    # --- Guilt inference (only on Anger rows) ---
    # Non-Anger sentences are treated as guilt = 0 (prob = 0.0) so the Excel
    # output never contains NA in the guilt columns.
    anger_mask = sent_df["prediction_name"] == ANGER_LABEL
    anger_sentences = sent_df.loc[anger_mask, "sentence"].astype(str).tolist()
    guilt_pred, guilt_prob = _batched_predict_guilt(
        anger_sentences, language=language,
        batch_size=batch_size, progress_callback=progress_callback,
    )

    sent_df["guilt"] = 0
    sent_df["guilt_prob"] = 0.0
    if anger_sentences:
        sent_df.loc[anger_mask, "guilt"] = guilt_pred
        sent_df.loc[anger_mask, "guilt_prob"] = guilt_prob
    sent_df["guilt"] = sent_df["guilt"].astype(int)
    sent_df["guilt_prob"] = sent_df["guilt_prob"].astype(float).round(4)

    # --- Save ---
    if output_path is None:
        output_path = input_path.with_name(input_path.stem + "_predicted.xlsx")
    output_path = Path(output_path)

    if progress_callback:
        progress_callback("saving", 0, 1, f"Saving {output_path.name}")

    sent_df.to_excel(output_path, index=False)

    if progress_callback:
        progress_callback("saving", 1, 1, "Saved")
        progress_callback("done", 1, 1, "Done")

    return output_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _tqdm_callback():
    bars: Dict[str, tqdm] = {}
    def cb(stage, current, total, msg):
        if stage not in bars and total and total > 1:
            bars[stage] = tqdm(total=total, desc=stage)
        if stage in bars:
            bars[stage].n = current
            bars[stage].set_description(msg)
            bars[stage].refresh()
            if current >= total:
                bars[stage].close()
    return cb


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Guilt detection pipeline (HU/EN).")
    parser.add_argument("input", help="Input .xlsx/.csv file with a 'text' column")
    parser.add_argument("-o", "--output", help="Output .xlsx path (default: <input>_predicted.xlsx)")
    parser.add_argument("-l", "--language", choices=["hu", "en"], default="hu",
                        help="Text language (selects guilt classifier)")
    parser.add_argument("-p", "--prefix", help="ID prefix (default: HU_FB_2026_election or EN_FB_2026_election)")
    parser.add_argument("-b", "--batch-size", type=int, default=32)
    args = parser.parse_args(argv)

    out = run_pipeline_with_progress(
        input_path=args.input,
        output_path=args.output,
        language=args.language,
        id_prefix=args.prefix,
        batch_size=args.batch_size,
        progress_callback=_tqdm_callback(),
    )
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
