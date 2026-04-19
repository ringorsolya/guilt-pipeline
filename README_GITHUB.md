# Guilt Detection Pipeline — Hungarian & English

Reproducible NLP pipeline for **emotion + guilt** classification on text data, supporting both **Hungarian (HU)** and **English (EN)**.

The pipeline combines:

| Stage | Model | Notes |
|-------|-------|-------|
| Emotion (6-class) | [`poltextlab/xlm-roberta-large-pooled-emotions6`](https://huggingface.co/poltextlab/xlm-roberta-large-pooled-emotions6) | Multilingual XLM-RoBERTa-Large, gated access |
| Guilt (binary, HU) | [`ringorsolya/guilt-classifier-v2`](https://huggingface.co/ringorsolya/guilt-classifier-v2) | Trained on Hungarian Anger sentences |
| Guilt (binary, EN) | [`ringorsolya/guilt-classifier-en`](https://huggingface.co/ringorsolya/guilt-classifier-en) | Trained on English Anger sentences |

The guilt classifier is only invoked on sentences whose top emotion is **Anger** (other emotions get `guilt = NA`).

---

## Live demo

A ready-to-use Gradio interface is hosted on HuggingFace Spaces:
**https://huggingface.co/spaces/ringorsolya/guilt-pipeline**

> Do not upload sensitive or non-anonymized research data to the public Space — run locally instead.

---

## Installation (local)

Requires Python ≥ 3.10.

```bash
git clone https://github.com/ringorsolya/guilt-pipeline.git
cd guilt-pipeline
python -m venv .venv && source .venv/bin/activate     # optional but recommended
pip install -r requirements.txt
```

### HuggingFace login (one-time, for the gated emotion model)

```bash
python -c "from huggingface_hub import login; login()"
```

You will be prompted for an access token. Create one at <https://huggingface.co/settings/tokens> (read scope is sufficient) and accept the [emotion model's licence](https://huggingface.co/poltextlab/xlm-roberta-large-pooled-emotions6).

---

## Usage

### 1. Gradio UI

```bash
python app.py
```

Open <http://127.0.0.1:7860>. Two tabs:

- **Batch processing** — upload an Excel/CSV with a `text` column, choose language and ID prefix, run, preview, download.
- **Single sentence** — instant classification of one typed sentence.

### 2. Command line

```bash
# Hungarian (default prefix HU_FB_2026_election)
python run_pipeline.py data/input.xlsx -l hu

# English with custom prefix
python run_pipeline.py data/tweets.csv -l en -p EN_TW_2024_brexit

# Custom output path and batch size
python run_pipeline.py data/input.xlsx -o results/out.xlsx -b 64
```

### 3. As a Python module

```python
from run_pipeline import run_pipeline_with_progress, predict_emotion, predict_guilt

# Full file:
out = run_pipeline_with_progress(
    "data/input.xlsx",
    language="hu",
    id_prefix="HU_FB_2026_election",
)
print(out)   # path to *_predicted.xlsx

# Single sentence:
print(predict_emotion("Ez felháborító, mit tettek!"))
print(predict_guilt("Ez felháborító, mit tettek!", language="hu"))
```

---

## Input format

The input file must contain a column named **`text`**. All other columns are preserved in the output.

| text |
|------|
| "Ez egy magyar bejegyzés." |
| "Második poszt szövege, két mondattal. Ez a második." |

## Output format

Each row in the output is a **sentence** (the original `text` rows are exploded by `split_sentences`):

| Column | Description |
|--------|-------------|
| `text_id` | Unique ID per original row, e.g. `HU_FB_2026_election_0001` |
| `sentence_id` | `{text_id}_{sent_index_4-digit}`, e.g. `HU_FB_2026_election_0001_0000` |
| `sentence` | The segmented sentence |
| `prediction_name` | Top emotion label (`Anger`, `Fear`, `Disgust`, `Sadness`, `Joy`, `None of them`) |
| `p_<label>` | Per-class probability for each of the 6 emotions |
| `guilt` | `0` / `1` for Anger sentences, `NA` otherwise |
| *original cols* | All original columns are kept |

---

## Hardware

The pipeline auto-selects the best device:

1. **CUDA** GPU if available
2. **Apple MPS** (Mac M-series) if available
3. **CPU** fallback

`PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically so MPS-incompatible ops fall back to CPU.

Approx. throughput (XLM-R-Large, batch 32):

| Hardware | ~sentences/sec |
|----------|----------------|
| RTX 3090 / A100 | 80–150 |
| Apple M2 Pro (MPS) | 8–15 |
| CPU only | 1–3 |

---

## Project structure

```
guilt-pipeline/
├── app.py              # Gradio UI
├── run_pipeline.py     # Pipeline + CLI + reusable functions
├── requirements.txt
├── README.md           # HF Space readme (with YAML frontmatter)
├── README_GITHUB.md    # This file
└── data/               # (gitignored) your local input data
```

---

## Citation

If you use this pipeline in academic work, please cite:

```bibtex
@misc{ring2026guilt,
  author       = {Orsolya Ring},
  title        = {Guilt Detection Pipeline for Hungarian and English Text Data},
  year         = {2026},
  howpublished = {\url{https://github.com/ringorsolya/guilt-pipeline}},
}
```

Underlying emotion model:

```bibtex
@misc{poltextlab_emotions6,
  author = {poltextlab},
  title  = {xlm-roberta-large-pooled-emotions6},
  url    = {https://huggingface.co/poltextlab/xlm-roberta-large-pooled-emotions6},
}
```

---

## Licence

MIT for the pipeline code. Underlying models retain their original licences (see HuggingFace model pages).

## Funding

The work was funded by the European Union (Horizon Europe, PLEDGE: Politics of Grievance and Democratic Governance), project number 101132560.

## Contact

ring.orsolya@gmail.com
