---
title: Guilt Detection HU/EN
colorFrom: indigo
colorTo: orange
sdk: gradio
sdk_version: 4.40.0
app_file: app.py
pinned: false
license: mit
short_description: Emotion + guilt classification for Hungarian and English text data
---

# Guilt Detection Pipeline — HU / EN

Érzelemdetektálás és bűntudat-klasszifikáció magyar és angol nyelvű szöveges adatokon.
Emotion detection and guilt classification pipeline for Hungarian and English text data.

## Mit csinál / What it does

1. **Betölt** egy Excel / CSV fájlt, amelyben van egy `text` oszlop.
2. **Egyedi ID-t rendel** minden szöveghez (pl. `HU_FB_2026_election_0001`) — a prefix szabadon beállítható.
3. **Mondatokra bontja** a szövegeket.
4. **Érzelmet osztályoz** mondatonként a `poltextlab/xlm-roberta-large-pooled-emotions6` többnyelvű modellel (6 osztály: Anger, Fear, Disgust, Sadness, Joy, None of them).
5. Ha a predikció **Anger**, lefuttatja a megfelelő **guilt-klasszifikátort**:
   - `hu` → `ringorsolya/guilt-classifier-v2`
   - `en` → `ringorsolya/guilt-classifier-en`
6. **Letöltheted** a gazdagított Excel-t (`*_predicted.xlsx`), vagy **egyetlen mondatot** is tesztelhetsz.

## Használat / Usage

**Batch fül / Batch tab:**

- Tölts fel egy `.xlsx` vagy `.csv` fájlt, amelyben van `text` oszlop.
- Válaszd ki a nyelvet (Magyar / English).
- Opcionálisan írd át az ID prefixet.
- Kattints a *Futtatás* gombra, majd a végén töltsd le az eredményt.

**Egyedi mondat / Single-sentence tab:**

- Írj be egy mondatot, válaszd ki a nyelvet, és azonnal látod az érzelmek valószínűségét + a guilt predikciót (ha Anger).

## Adatvédelem / Privacy

Ez az app nyilvános szerveren fut. **Ne tölts fel érzékeny, nem anonimizált kutatási adatot.**
This app runs on a public server. **Do not upload sensitive, non-anonymized research data.**

## Technikai részletek / Technical notes

- A gated `poltextlab/xlm-roberta-large-pooled-emotions6` modellhez `HF_TOKEN` Space Secret szükséges.
- A tokenizer az alap `xlm-roberta-large` tokenizerből töltődik (a model repóban lévő tokenizer inkomplett).
- GPU (CUDA / Apple MPS) automatikusan használva, ha elérhető.

## Lokális futtatás / Local run

```bash
pip install -r requirements.txt
python -c "from huggingface_hub import login; login()"   # first time only
python app.py                                             # Gradio UI
# or CLI:
python run_pipeline.py input.xlsx -l hu -p HU_FB_2026_election
```

## Hivatkozás / Citation

```
Ring, O. (2026). Guilt Detection Pipeline for Hungarian and English Text Data.
https://huggingface.co/spaces/ringorsolya/guilt-pipeline
```

## Funding

The work was funded by the European Union (Horizon Europe, PLEDGE: Politics of Grievance and Democratic Governance), project number 101132560.
