"""
Gradio UI for the Hungarian / English guilt detection pipeline.

Layout (single page, stacked):
  1. Single-sentence test  (top)
  2. Batch processing      (below)
  3. Models info           (bottom)

Interface language (HU/EN) is independent from the model language (which guilt
classifier to use). Switching the UI language re-renders every label, button,
heading and help text.

Run locally:
    python app.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr
import pandas as pd

from run_pipeline import (
    run_pipeline_with_progress,
    predict_emotion,
    predict_guilt_with_prob,
    DEFAULT_ID_PREFIX_HU,
    DEFAULT_ID_PREFIX_EN,
    ANGER_LABEL,
)

# ---------------------------------------------------------------------------
# Optional HF login (for gated emotion model).
# ---------------------------------------------------------------------------
_HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
if _HF_TOKEN:
    try:
        from huggingface_hub import login
        login(token=_HF_TOKEN, add_to_git_credential=False)
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] HF login failed: {e}")


# ---------------------------------------------------------------------------
# Translations
# ---------------------------------------------------------------------------

TR = {
    "hu": {
        "ui_lang_label": "Felület nyelve",
        "ui_lang_hu": "Magyar",
        "ui_lang_en": "English",

        "hero_title": "Guilt Detection Pipeline — HU / EN",
        "hero_subtitle": "Érzelemdetektálás és bűntudat-klasszifikáció magyar és angol nyelvű szöveges adatokon.",

        "privacy_title": "Adatvédelmi figyelmeztetés",
        "privacy_body": "Ez az app publikus szerveren fut. Ne tölts fel érzékeny, nem anonimizált kutatási adatot.",

        "section_single": "Egyedi mondat",
        "section_batch": "Batch feldolgozás",

        "sentence_label": "Mondat",
        "sentence_placeholder": "Írj ide egy mondatot…",
        "model_lang_label": "Szöveg nyelve (modellválasztás)",
        "analyse_btn": "Elemzés",
        "emotions_label": "Érzelmek",
        "examples_label": "Példák",

        "file_label": "Excel / CSV fájl",
        "req_title": "Minimum követelmény",
        "req_body": ("Az input fájlnak tartalmaznia kell egy <code>text</code> oszlopot "
                     "a feldolgozandó szöveggel."),
        "req_id_title": "Az ID oszlopokról",
        "req_id_body": (
            "Az alkalmazás automatikusan generálja az azonosítókat a megadott ID prefix "
            "alapján:<br>"
            "• <code>text_id</code>: <code>&lt;prefix&gt;_&lt;sorszám&gt;</code> "
            "(pl. <code>HU_FB_2026_election_0001</code>) — minden bemeneti sorhoz egy.<br>"
            "• <code>sentence_id</code>: <code>&lt;text_id&gt;_&lt;mondatsorszám&gt;</code> "
            "(pl. <code>HU_FB_2026_election_0001_0000</code>) — mondatra bontás után egy-egy.<br>"
            "Ha az inputban már van <code>id</code> oszlop, azt megtartjuk, de nem használjuk "
            "a pipeline-azonosításra."
        ),
        "eta_title": "Várható futási idő 1000 sorra",
        "eta_assumption": "feltételezés: ~{n} mondat/sor · eszköz: <b>{device}</b> (~{tput} mondat/s)",
        "eta_note": "a tényleges idő a szöveghossztól függően változhat",
        "model_lang_info": "Ez választja ki a nyelvspecifikus guilt modellt.",
        "prefix_label": "ID prefix",
        "prefix_info": "Például: HU_FB_2026_election, EN_TW_2024_brexit",
        "run_btn": "Futtatás",
        "download_label": "Letöltés",
        "preview_label": "Előnézet (első 100 sor)",

        "models_title": "Modellek",
        "models_emotion": "6 osztály, többnyelvű XLM-RoBERTa-Large",
        "models_guilt_hu": "bináris (bűntudat / nincs), XLM-RoBERTa-base, magyar nyelvű fine-tune, csak Anger mondatokra",
        "models_guilt_en": "bináris (bűntudat / nincs), XLM-RoBERTa-base, angol nyelvű fine-tune, csak Anger mondatokra",
        "models_hint": "A modellnevekre kattintva megnyílik a HuggingFace oldaluk, ahol a részletes metrikák, tanítási adatok és model card olvasható.",
        "cite_title": "Hivatkozás és további információ",
        "cite_more_info": "A pipeline működéséről és a hátteréről bővebben itt olvashat:",
        "cite_more_info_link_text": "GuiltRoBERTa — a tanulmány és dokumentáció",
        "cite_please": "Kérjük, a használat esetén hivatkozza:",
        "cite_ref": ("Ring, Orsolya – Szabó, Gabriella – Üveges, István: "
                     "<i>GuiltRoBERTa: A Two-Stage Classifier for Automated Detection "
                     "of Guilt-Assignment Rhetoric in Political Discourse.</i>"),
        "cite_ref_note": "(a pontos bibliográfiai adatok — folyóirat, év, oldalszám — hamarosan kiegészülnek)",
        "funding": ("The work was funded by the European Union (Horizon Europe, "
                    "PLEDGE: Politics of Grievance and Democratic Governance), "
                    "project number 101132560."),

        # Inline result / warning strings
        "guilt_card_title": "BŰNTUDAT",
        "guilt_card_sub_yes": "a modell bűntudatot valószínűsít",
        "guilt_card_sub_no": "a modell nem valószínűsít bűntudatot",
        "guilt_card_sub_na": "nem Anger — a guilt modell nem fut",
        "guilt_yes": "bűntudat",
        "guilt_no": "nincs bűntudat",
        "not_anger": "Nem Anger, ezért a guilt modell nem fut. Top label: **{label}**.",
        "need_file": "Kérlek, tölts fel egy fájlt.",
        "need_sentence": "Írj be egy mondatot.",
        "stat_processed": "Feldolgozva",
        "stat_language": "Nyelv",
        "stat_prefix": "ID prefix",
        "stat_emotion_dist": "Érzelmek eloszlása",
        "stat_anger_n": "Anger mondatok",
        "stat_sentences_unit": "mondat",
    },
    "en": {
        "ui_lang_label": "Interface language",
        "ui_lang_hu": "Magyar",
        "ui_lang_en": "English",

        "hero_title": "Guilt Detection Pipeline — HU / EN",
        "hero_subtitle": "Emotion detection and guilt classification on Hungarian and English text data.",

        "privacy_title": "Privacy notice",
        "privacy_body": "This app runs on a public server. Do not upload sensitive, non-anonymized research data.",

        "section_single": "Single sentence",
        "section_batch": "Batch processing",

        "sentence_label": "Sentence",
        "sentence_placeholder": "Type a sentence here…",
        "model_lang_label": "Text language (model selection)",
        "analyse_btn": "Analyse",
        "emotions_label": "Emotions",
        "examples_label": "Examples",

        "file_label": "Excel / CSV file",
        "req_title": "Minimum requirement",
        "req_body": ("The input file must contain a <code>text</code> column "
                     "with the text to process."),
        "req_id_title": "About the ID columns",
        "req_id_body": (
            "The app generates identifiers automatically from the ID prefix you provide:<br>"
            "• <code>text_id</code>: <code>&lt;prefix&gt;_&lt;row-number&gt;</code> "
            "(e.g. <code>EN_FB_2026_election_0001</code>) — one per input row.<br>"
            "• <code>sentence_id</code>: <code>&lt;text_id&gt;_&lt;sentence-index&gt;</code> "
            "(e.g. <code>EN_FB_2026_election_0001_0000</code>) — one per segmented sentence.<br>"
            "If your input already has an <code>id</code> column, it is kept as-is but not "
            "used for pipeline identification."
        ),
        "eta_title": "Estimated runtime per 1000 rows",
        "eta_assumption": "assumption: ~{n} sentences/row · device: <b>{device}</b> (~{tput} sent/s)",
        "eta_note": "actual time varies with text length",
        "model_lang_info": "Selects the language-specific guilt model.",
        "prefix_label": "ID prefix",
        "prefix_info": "E.g.: HU_FB_2026_election, EN_TW_2024_brexit",
        "run_btn": "Run",
        "download_label": "Download",
        "preview_label": "Preview (first 100 rows)",

        "models_title": "Models",
        "models_emotion": "6 classes, multilingual XLM-RoBERTa-Large",
        "models_guilt_hu": "binary (guilt / none), XLM-RoBERTa-base, Hungarian fine-tune, runs on Anger sentences only",
        "models_guilt_en": "binary (guilt / none), XLM-RoBERTa-base, English fine-tune, runs on Anger sentences only",
        "models_hint": "Click a model name to open its HuggingFace page for detailed metrics, training data, and model card.",
        "cite_title": "Citation & further information",
        "cite_more_info": "For more on how the pipeline works and its background, see:",
        "cite_more_info_link_text": "GuiltRoBERTa — paper and documentation",
        "cite_please": "Please cite this work as:",
        "cite_ref": ("Ring, Orsolya – Szabó, Gabriella – Üveges, István: "
                     "<i>GuiltRoBERTa: A Two-Stage Classifier for Automated Detection "
                     "of Guilt-Assignment Rhetoric in Political Discourse.</i>"),
        "cite_ref_note": "(full bibliographic details — venue, year, pages — to follow)",
        "funding": ("The work was funded by the European Union (Horizon Europe, "
                    "PLEDGE: Politics of Grievance and Democratic Governance), "
                    "project number 101132560."),

        "guilt_card_title": "GUILT",
        "guilt_card_sub_yes": "the model predicts guilt",
        "guilt_card_sub_no": "the model does not predict guilt",
        "guilt_card_sub_na": "not Anger — the guilt model is not run",
        "guilt_yes": "guilty",
        "guilt_no": "not guilty",
        "not_anger": "Not Anger, so the guilt model is not run. Top label: **{label}**.",
        "need_file": "Please upload a file.",
        "need_sentence": "Please enter a sentence.",
        "stat_processed": "Processed",
        "stat_language": "Language",
        "stat_prefix": "ID prefix",
        "stat_emotion_dist": "Emotion distribution",
        "stat_anger_n": "Anger sentences",
        "stat_sentences_unit": "sentences",
    },
}

DEFAULT_UI_LANG = "en"

# Placeholder: replace with the final paper / project page when available.
CITE_URL = "#"

LANG_CHOICES = ["Magyar (HU)", "English (EN)"]   # model language choices (stable)

# Model language options are language names, which stay in their own language
# by convention (cf. Wikipedia: Deutsch, Français…). They don't need translating.


# ---------------------------------------------------------------------------
# Device / runtime estimate
# ---------------------------------------------------------------------------

def _detect_device_label() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "GPU (CUDA)"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "GPU (Apple MPS)"
        return "CPU"
    except Exception:  # noqa: BLE001
        return "CPU"


_THROUGHPUT = {
    "GPU (CUDA)":      100.0,
    "GPU (Apple MPS)":  10.0,
    "CPU":               2.0,
}
_AVG_SENT_PER_ROW = 2.0


def _fmt_time(seconds: float, lang: str) -> str:
    seconds = max(1, int(seconds))
    if seconds < 60:
        return f"{seconds} mp" if lang == "hu" else f"{seconds} s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m} perc" if lang == "hu" else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} ó {m} perc" if lang == "hu" else f"{h} h {m} min"


def render_eta(ui_lang: str) -> str:
    s = TR[ui_lang]
    device = _detect_device_label()
    tput = _THROUGHPUT.get(device, 2.0)
    eta_seconds = (1000 * _AVG_SENT_PER_ROW / tput) * 1.2
    eta_txt = _fmt_time(eta_seconds, ui_lang)
    meta = s["eta_assumption"].format(
        n=int(_AVG_SENT_PER_ROW), device=device, tput=int(tput)
    )
    return (
        "<div class='eta-box eta-ok'>"
        f"<b>{s['eta_title']}:</b> ~{eta_txt}"
        f"<span class='eta-meta'>{meta} · {s['eta_note']}</span>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# HTML renderers (language-aware)
# ---------------------------------------------------------------------------

def render_hero(ui_lang: str) -> str:
    s = TR[ui_lang]
    return f"""
<div id="pledge-hero">
  <span class="brand"><b>PLEDGE</b> &nbsp;·&nbsp; Politics of Grievance and Democratic Governance</span>
  <h1>{s['hero_title']}</h1>
  <p>{s['hero_subtitle']}</p>
</div>
"""


def render_privacy(ui_lang: str) -> str:
    s = TR[ui_lang]
    return f"""
<div id="pledge-warn">
<b>{s['privacy_title']}.</b> {s['privacy_body']}
</div>
"""


def render_section_title(ui_lang: str, key: str) -> str:
    return f'<div class="pledge-section-title">{TR[ui_lang][key]}</div>'


def render_requirements(ui_lang: str) -> str:
    s = TR[ui_lang]
    return f"""
<div class="pledge-req">
  <div class="req-row">
    <span class="req-title">{s['req_title']}:</span>
    <span>{s['req_body']}</span>
    <span class="info-bubble" tabindex="0" aria-label="{s['req_id_title']}">i<span class="info-tip"><b>{s['req_id_title']}</b>{s['req_id_body']}</span></span>
  </div>
</div>
"""


def render_models(ui_lang: str) -> str:
    s = TR[ui_lang]
    return f"""
<div id="pledge-models">
  <div class="hdr">{s['models_title']}</div>
  <ul style="margin:4px 0 0;padding-left:18px;line-height:1.7">
    <li><b>Emotion:</b>
      <a href="https://huggingface.co/poltextlab/xlm-roberta-large-pooled-emotions6"
         target="_blank" rel="noopener"><code>poltextlab/xlm-roberta-large-pooled-emotions6</code></a>
      — {s['models_emotion']}</li>
    <li><b>Guilt (HU):</b>
      <a href="https://huggingface.co/ringorsolya/guilt-classifier-v2"
         target="_blank" rel="noopener"><code>ringorsolya/guilt-classifier-v2</code></a>
      — {s['models_guilt_hu']}</li>
    <li><b>Guilt (EN):</b>
      <a href="https://huggingface.co/ringorsolya/guilt-classifier-en"
         target="_blank" rel="noopener"><code>ringorsolya/guilt-classifier-en</code></a>
      — {s['models_guilt_en']}</li>
  </ul>
  <div class="models-hint">{s['models_hint']}</div>
</div>
"""


def render_footer(ui_lang: str) -> str:
    return f"""
<div id="pledge-footer">
  {TR[ui_lang]['funding']}
</div>
"""


def render_citation(ui_lang: str) -> str:
    s = TR[ui_lang]
    link_attrs = 'target="_blank" rel="noopener"' if CITE_URL != "#" else ""
    return f"""
<div id="pledge-citation">
  <div class="cite-hdr">{s['cite_title']}</div>
  <p class="cite-line">
    {s['cite_more_info']}
    <a href="{CITE_URL}" {link_attrs}>{s['cite_more_info_link_text']}</a>
  </p>
  <p class="cite-please">{s['cite_please']}</p>
  <blockquote class="cite-ref">
    {s['cite_ref']}
    <div class="cite-note">{s['cite_ref_note']}</div>
  </blockquote>
</div>
"""


def render_guilt_card(ui_lang: str,
                      pct: Optional[float] = None,
                      label: Optional[int] = None,
                      is_anger: bool = True) -> str:
    """Render the big guilt % stat card. If no inference yet, show a dim placeholder."""
    s = TR[ui_lang]
    title = s["guilt_card_title"]
    if not is_anger:
        sub = s["guilt_card_sub_na"]
        return (
            "<div class='guilt-stat na'>"
            f"<div class='stat-lbl'>{title}</div>"
            "<div class='stat-val'>—</div>"
            f"<div class='stat-sub'>{sub}</div>"
            "</div>"
        )
    if pct is None:
        return (
            "<div class='guilt-stat empty'>"
            f"<div class='stat-lbl'>{title}</div>"
            "<div class='stat-val'>—</div>"
            f"<div class='stat-sub'>&nbsp;</div>"
            "</div>"
        )
    sub = s["guilt_card_sub_yes"] if label == 1 else s["guilt_card_sub_no"]
    cls = "pos" if label == 1 else "neg"
    return (
        f"<div class='guilt-stat {cls}'>"
        f"<div class='stat-lbl'>{title}</div>"
        f"<div class='stat-val'>{pct:.1f}%</div>"
        f"<div class='stat-sub'>{sub}</div>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Progress bridge
# ---------------------------------------------------------------------------

STAGE_WEIGHTS = {
    "loading":   (0.00, 0.02),
    "splitting": (0.02, 0.05),
    "emotion":   (0.05, 0.80),
    "guilt":     (0.80, 0.97),
    "saving":    (0.97, 1.00),
    "done":      (1.00, 1.00),
}


def _make_progress_bridge(progress: gr.Progress):
    def cb(stage: str, current: int, total: int, msg: str):
        lo, hi = STAGE_WEIGHTS.get(stage, (0.0, 1.0))
        frac = 0.0 if total == 0 else min(1.0, current / max(1, total))
        value = lo + (hi - lo) * frac
        progress(value, desc=msg)
    return cb


# ---------------------------------------------------------------------------
# Batch handler
# ---------------------------------------------------------------------------

def run_batch(file_obj, model_lang_label: str, id_prefix: str, ui_lang: str,
              progress: gr.Progress = gr.Progress()) -> Tuple[pd.DataFrame, str, str]:
    s = TR[ui_lang]
    if file_obj is None:
        return pd.DataFrame(), s["need_file"], None

    language = "hu" if model_lang_label.startswith("Magyar") else "en"
    prefix = (id_prefix or "").strip() or (DEFAULT_ID_PREFIX_HU if language == "hu" else DEFAULT_ID_PREFIX_EN)

    input_path = Path(file_obj.name if hasattr(file_obj, "name") else file_obj)
    out_dir = Path(tempfile.mkdtemp(prefix="guilt_out_"))
    output_path = out_dir / (input_path.stem + "_predicted.xlsx")

    out = run_pipeline_with_progress(
        input_path=input_path,
        output_path=output_path,
        language=language,
        id_prefix=prefix,
        progress_callback=_make_progress_bridge(progress),
    )

    df = pd.read_excel(out)
    preview = df.head(100)

    n_sent = len(df)
    emo_counts = df["prediction_name"].value_counts().to_dict() if "prediction_name" in df.columns else {}
    n_guilt = int((df.get("guilt") == 1).sum()) if "guilt" in df.columns else 0
    n_anger = emo_counts.get(ANGER_LABEL, 0)

    lines = [
        f"**{s['stat_processed']}:** {n_sent} {s['stat_sentences_unit']}",
        f"**{s['stat_language']}:** `{language}`",
        f"**{s['stat_prefix']}:** `{prefix}`",
        "",
        f"**{s['stat_emotion_dist']}:**",
    ]
    for lbl, cnt in sorted(emo_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {lbl}: {cnt}")
    lines.append("")
    lines.append(f"**{s['stat_anger_n']}:** {n_anger}")
    lines.append(f"**Guilt = 1:** {n_guilt}")

    return preview, "\n".join(lines), str(out)


# ---------------------------------------------------------------------------
# Single-sentence handler
# ---------------------------------------------------------------------------

def run_single(sentence: str, model_lang_label: str, ui_lang: str) -> Tuple[dict, str, str]:
    """Returns (emotion dict, guilt stat-card HTML, guilt detail markdown)."""
    s = TR[ui_lang]
    if not sentence or not sentence.strip():
        return {}, render_guilt_card(ui_lang), s["need_sentence"]
    language = "hu" if model_lang_label.startswith("Magyar") else "en"

    emo_probs = predict_emotion(sentence)
    top_label = max(emo_probs, key=emo_probs.get)

    if top_label == ANGER_LABEL:
        guilt, prob = predict_guilt_with_prob(sentence, language=language)
        pct = prob * 100.0
        card = render_guilt_card(ui_lang, pct=pct, label=guilt, is_anger=True)
        label_txt = s["guilt_yes"] if guilt == 1 else s["guilt_no"]
        detail = f"**Guilt:** `{guilt}` ({label_txt}) · p = {prob:.3f}"
    else:
        card = render_guilt_card(ui_lang, is_anger=False)
        detail = "_" + s["not_anger"].format(label=top_label) + "_"

    return emo_probs, card, detail


# ---------------------------------------------------------------------------
# UI language switcher
# ---------------------------------------------------------------------------

def _ui_lang_key(radio_value: str) -> str:
    return "en" if radio_value.lower().startswith("english") else "hu"


# ---------------------------------------------------------------------------
# Theme / CSS
# ---------------------------------------------------------------------------

PLEDGE_NAVY = "#0C2E5E"
PLEDGE_ACCENT = "#4F7AA6"        # medium blue, replaces former orange accent
PLEDGE_ACCENT_DK = "#3A5F88"     # button hover
PLEDGE_ACCENT_LT = "#A9C2DA"     # light-blue tint (borders)
PLEDGE_ACCENT_BG = "#E8F0F7"     # very light blue surface

pledge_theme = gr.themes.Soft(
    primary_hue=gr.themes.Color(
        c50="#F3F7FB", c100="#E8F0F7", c200="#CEDDEC", c300="#A9C2DA",
        c400="#7FA1C2", c500=PLEDGE_ACCENT, c600="#3A5F88", c700="#274872",
        c800="#14468F", c900=PLEDGE_NAVY, c950="#081E3F",
    ),
    secondary_hue=gr.themes.Color(
        c50="#F3F7FB", c100="#E8F0F7", c200="#CEDDEC", c300="#A9C2DA",
        c400="#7FA1C2", c500="#4F7AA6", c600="#3A5F88", c700="#274872",
        c800="#14468F", c900=PLEDGE_NAVY, c950="#081E3F",
    ),
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="linear-gradient(180deg,#EEF3F9,#E3ECF5)",
    body_text_color=PLEDGE_NAVY,
    background_fill_primary="#ffffff",
    background_fill_secondary="#F3F7FB",
    border_color_primary="#D6E0EC",
    block_title_text_color=PLEDGE_NAVY,
    block_label_text_color=PLEDGE_NAVY,
    button_primary_background_fill=PLEDGE_NAVY,
    button_primary_background_fill_hover="#14468F",
    button_primary_text_color="#ffffff",
)

CUSTOM_CSS = """
#pledge-hero {
    background: #0C2E5E;
    color: #ffffff;
    border-radius: 14px;
    padding: 26px 28px 22px;
    margin-bottom: 14px;
}
#pledge-hero h1 { color:#ffffff !important; margin: 6px 0 8px; font-size: 1.75rem; }
#pledge-hero p  { color:#C9D7E8 !important; margin: 0; line-height: 1.55; }
#pledge-hero .brand {
    display:inline-block; font-size:12px; letter-spacing:.04em;
    background: rgba(255,255,255,.08);
    border: 1px solid rgba(255,255,255,.18);
    padding: 3px 10px; border-radius: 999px; color:#E8F0F7;
    margin-bottom: 6px;
}
#pledge-hero .brand b { color:#A9C2DA; }
#pledge-warn {
    background:#F3F7FB; border:1px solid #CEDDEC; color:#274872;
    padding:10px 14px; border-radius:10px; font-size:13.5px; margin-bottom:18px;
}
.pledge-section-title {
    margin: 6px 0 10px; padding: 0 0 0 12px;
    border-left: 4px solid #4F7AA6;
    font-size: 17px; font-weight: 700; color: #0C2E5E;
}
.eta-box {
    padding: 10px 14px; border-radius: 8px; font-size: 13px; margin: 10px 0 0;
    border: 1px solid #CEDDEC; background:#E8F0F7; color:#274872;
}
.eta-box.eta-ok   { background:#E8F0F7; border-color:#CEDDEC; color:#274872; }
.eta-box.eta-warn { background:#FEF2F2; border-color:#FECACA; color:#991B1B; }
.eta-box .eta-meta{ display:block; margin-top:4px; font-size:12px; color:#5A6B83; }
#pledge-models {
    border-left: 4px solid #4F7AA6;
    background: #F3F7FB;
    padding: 14px 18px;
    border-radius: 10px;
    font-size: 13.5px;
    margin-top: 22px;
}
#pledge-models .hdr {
    font-weight:700; color:#0C2E5E; margin-bottom:8px;
    font-size:12.5px; text-transform:uppercase; letter-spacing:.06em;
}
#pledge-models code {
    background:#fff; padding:1px 6px; border-radius:6px;
    border:1px solid #D6E0EC; font-size:12.5px; color:#0C2E5E;
}
#pledge-models a { text-decoration:none; }
#pledge-models a code {
    transition: all .15s ease;
    border-color:#A9C2DA;
}
#pledge-models a:hover code {
    background:#E8F0F7; border-color:#4F7AA6; color:#0C2E5E;
}
#pledge-models .models-hint {
    margin-top:10px; font-size:11.5px; color:#5A6B83;
    font-style:italic;
}
#pledge-footer {
    margin-top: 16px; padding: 14px 18px;
    background:#E8F0F7; border:1px solid #D6E0EC;
    border-left: 4px solid #4F7AA6;
    border-radius: 10px;
    color:#0C2E5E; font-size:12.5px; line-height:1.55;
}
#pledge-citation {
    margin-top: 20px; padding: 16px 20px;
    background:#ffffff; border:1px solid #D6E0EC;
    border-left: 4px solid #4F7AA6;
    border-radius: 10px;
    color:#0C2E5E; font-size:13px; line-height:1.6;
}
#pledge-citation .cite-hdr {
    font-weight:700; font-size:12.5px;
    text-transform:uppercase; letter-spacing:.06em;
    color:#0C2E5E; margin-bottom:8px;
}
#pledge-citation .cite-line { margin:0 0 6px; }
#pledge-citation .cite-line a {
    color:#3A5F88; text-decoration:underline; text-underline-offset:2px;
}
#pledge-citation .cite-line a:hover { color:#14468F; }
#pledge-citation .cite-please { margin:10px 0 4px; font-weight:600; color:#274872; }
#pledge-citation .cite-ref {
    background:#F3F7FB; border-left:3px solid #A9C2DA;
    margin:4px 0 0; padding:10px 12px;
    border-radius:0 6px 6px 0;
    font-size:12.5px; color:#0C2E5E;
}
#pledge-citation .cite-note {
    margin-top:6px; font-size:11.5px; color:#5A6B83; font-style:italic;
}
input:focus, textarea:focus { outline-color: #4F7AA6 !important; }

.pledge-req {
    background:#F3F7FB; border:1px solid #D6E0EC;
    border-left:4px solid #4F7AA6;
    border-radius:10px; padding:10px 14px;
    margin: 4px 0 10px; font-size:12.5px; line-height:1.55;
    color:#0C2E5E;
}
.pledge-req .req-row {
    display:flex; align-items:center; gap:8px; flex-wrap:wrap;
}
.pledge-req .req-title {
    font-weight:700; font-size:11.5px; text-transform:uppercase;
    letter-spacing:.06em; color:#0C2E5E;
}
.pledge-req code {
    background:#fff; padding:1px 5px; border-radius:5px;
    border:1px solid #D6E0EC; font-size:12px; color:#0C2E5E;
}

.info-bubble {
    display:inline-flex; align-items:center; justify-content:center;
    width:18px; height:18px; border-radius:50%;
    background:#4F7AA6; color:#ffffff;
    font-size:11.5px; font-weight:700; font-family:Georgia, "Times New Roman", serif;
    font-style:italic; cursor:help; position:relative; user-select:none;
    flex-shrink:0;
}
.info-bubble:hover, .info-bubble:focus { background:#3A5F88; outline:none; }
.info-bubble .info-tip {
    display:none; position:absolute; bottom:calc(100% + 8px); left:-10px;
    background:#0C2E5E; color:#fff;
    padding:12px 14px; border-radius:10px;
    font-size:12.5px; font-weight:400; font-style:normal;
    font-family:inherit; line-height:1.55; letter-spacing:0;
    width:340px; max-width:92vw; z-index:100;
    box-shadow: 0 6px 20px rgba(12,46,94,.25);
    white-space:normal; text-align:left;
}
.info-bubble:hover .info-tip, .info-bubble:focus .info-tip { display:block; }
.info-bubble .info-tip b {
    display:block; color:#A9C2DA; font-size:11px;
    text-transform:uppercase; letter-spacing:.06em; margin-bottom:6px;
}
.info-bubble .info-tip code {
    background:rgba(255,255,255,.12); color:#fff;
    border:1px solid rgba(255,255,255,.2);
    padding:1px 5px; border-radius:4px; font-size:11.5px;
}

.guilt-stat {
    background: linear-gradient(135deg,#0C2E5E 0%, #14468F 100%);
    color:#fff;
    border-radius: 12px;
    border-left: 4px solid #4F7AA6;
    padding: 16px 18px 14px;
    margin-top: 12px;
    box-shadow: 0 1px 2px rgba(12,46,94,.12);
}
.guilt-stat .stat-lbl {
    font-size:11.5px; letter-spacing:.12em; text-transform:uppercase;
    color:#A9C2DA; font-weight:700; margin-bottom:6px;
}
.guilt-stat .stat-val {
    font-size:36px; font-weight:700; line-height:1.1;
    letter-spacing:-.01em; color:#ffffff;
}
.guilt-stat .stat-sub {
    margin-top:6px; font-size:12.5px; color:#C9D7E8; line-height:1.4;
}
.guilt-stat.neg   { background: linear-gradient(135deg,#27406B 0%, #14468F 100%); }
.guilt-stat.na    { background:#E8F0F7; color:#0C2E5E; border-left-color:#9DB3CE; }
.guilt-stat.na .stat-lbl  { color:#5A6B83; }
.guilt-stat.na .stat-val  { color:#9DB3CE; }
.guilt-stat.na .stat-sub  { color:#5A6B83; }
.guilt-stat.empty { background:#F3F7FB; color:#0C2E5E; border-left-color:#D6E0EC; }
.guilt-stat.empty .stat-lbl { color:#9DB3CE; }
.guilt-stat.empty .stat-val { color:#C9D7E8; }
"""


# ---------------------------------------------------------------------------
# Build UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="Guilt Detection — HU/EN (PLEDGE)", theme=pledge_theme, css=CUSTOM_CSS) as demo:

    # hidden state that tracks current UI language
    ui_lang_state = gr.State(DEFAULT_UI_LANG)

    hero_html = gr.HTML(render_hero(DEFAULT_UI_LANG))

    with gr.Row():
        with gr.Column(scale=1):
            ui_lang_radio = gr.Radio(
                choices=[TR[DEFAULT_UI_LANG]["ui_lang_hu"], TR[DEFAULT_UI_LANG]["ui_lang_en"]],
                value=(TR[DEFAULT_UI_LANG]["ui_lang_en"] if DEFAULT_UI_LANG == "en"
                       else TR[DEFAULT_UI_LANG]["ui_lang_hu"]),
                label=TR[DEFAULT_UI_LANG]["ui_lang_label"],
            )
        with gr.Column(scale=3):
            pass

    privacy_html = gr.HTML(render_privacy(DEFAULT_UI_LANG))

    # =========================================================
    # 1. SINGLE SENTENCE
    # =========================================================
    section_single_html = gr.HTML(render_section_title(DEFAULT_UI_LANG, "section_single"))

    with gr.Row():
        with gr.Column():
            sent_in = gr.Textbox(
                lines=3,
                label=TR[DEFAULT_UI_LANG]["sentence_label"],
                placeholder=TR[DEFAULT_UI_LANG]["sentence_placeholder"],
            )
            lang_single = gr.Radio(
                LANG_CHOICES, value=LANG_CHOICES[0],
                label=TR[DEFAULT_UI_LANG]["model_lang_label"],
            )
            single_btn = gr.Button(TR[DEFAULT_UI_LANG]["analyse_btn"], variant="primary")
            single_examples = gr.Examples(
                examples=[
                    ["Ez felháborító, mit csinálnak velünk!", LANG_CHOICES[0]],
                    ["Sajnálom, amit tettem, nagyon rosszul érzem magam.", LANG_CHOICES[0]],
                    ["Nagyon boldog vagyok ma!", LANG_CHOICES[0]],
                    ["This is absolutely outrageous, how dare they!", LANG_CHOICES[1]],
                    ["I'm so sorry for what I did, I feel terrible.", LANG_CHOICES[1]],
                ],
                inputs=[sent_in, lang_single],
                label=TR[DEFAULT_UI_LANG]["examples_label"],
            )
        with gr.Column():
            emo_out = gr.Label(label=TR[DEFAULT_UI_LANG]["emotions_label"], num_top_classes=6)
            guilt_card = gr.HTML(render_guilt_card(DEFAULT_UI_LANG))
            guilt_out = gr.Markdown()

    single_btn.click(
        fn=run_single,
        inputs=[sent_in, lang_single, ui_lang_state],
        outputs=[emo_out, guilt_card, guilt_out],
    )

    # =========================================================
    # 2. BATCH PROCESSING
    # =========================================================
    section_batch_html = gr.HTML(render_section_title(DEFAULT_UI_LANG, "section_batch"))

    with gr.Row():
        with gr.Column(scale=1):
            file_in = gr.File(
                label=TR[DEFAULT_UI_LANG]["file_label"],
                file_types=[".xlsx", ".xls", ".csv"],
            )
            req_html = gr.HTML(render_requirements(DEFAULT_UI_LANG))
            eta_html = gr.HTML(render_eta(DEFAULT_UI_LANG))
            lang_in = gr.Radio(
                LANG_CHOICES, value=LANG_CHOICES[0],
                label=TR[DEFAULT_UI_LANG]["model_lang_label"],
                info=TR[DEFAULT_UI_LANG]["model_lang_info"],
            )
            prefix_in = gr.Textbox(
                value=DEFAULT_ID_PREFIX_HU,
                label=TR[DEFAULT_UI_LANG]["prefix_label"],
                info=TR[DEFAULT_UI_LANG]["prefix_info"],
            )

            def _default_prefix(lang_label):
                return DEFAULT_ID_PREFIX_HU if lang_label.startswith("Magyar") else DEFAULT_ID_PREFIX_EN
            lang_in.change(fn=_default_prefix, inputs=lang_in, outputs=prefix_in)

            run_btn = gr.Button(TR[DEFAULT_UI_LANG]["run_btn"], variant="primary")

        with gr.Column(scale=2):
            stats_md = gr.Markdown()
            out_file = gr.File(label=TR[DEFAULT_UI_LANG]["download_label"])

    preview = gr.Dataframe(
        label=TR[DEFAULT_UI_LANG]["preview_label"],
        wrap=True,
    )

    run_btn.click(
        fn=run_batch,
        inputs=[file_in, lang_in, prefix_in, ui_lang_state],
        outputs=[preview, stats_md, out_file],
    )

    # =========================================================
    # 3. MODELS + CITATION + FOOTER
    # =========================================================
    models_html = gr.HTML(render_models(DEFAULT_UI_LANG))
    citation_html = gr.HTML(render_citation(DEFAULT_UI_LANG))
    footer_html = gr.HTML(render_footer(DEFAULT_UI_LANG))

    # =========================================================
    # UI-language change: re-render everything
    # =========================================================
    def _switch_ui_lang(radio_value):
        lang = _ui_lang_key(radio_value)
        s = TR[lang]
        return (
            # state
            lang,
            # HTML blocks
            render_hero(lang),
            render_privacy(lang),
            render_section_title(lang, "section_single"),
            render_section_title(lang, "section_batch"),
            render_requirements(lang),
            render_eta(lang),
            render_guilt_card(lang),
            render_models(lang),
            render_citation(lang),
            render_footer(lang),
            # component updates
            gr.update(label=s["ui_lang_label"],
                      choices=[s["ui_lang_hu"], s["ui_lang_en"]],
                      value=(s["ui_lang_en"] if lang == "en" else s["ui_lang_hu"])),
            gr.update(label=s["sentence_label"], placeholder=s["sentence_placeholder"]),
            gr.update(label=s["model_lang_label"]),
            gr.update(value=s["analyse_btn"]),
            gr.update(label=s["emotions_label"]),
            gr.update(label=s["file_label"]),
            gr.update(label=s["model_lang_label"], info=s["model_lang_info"]),
            gr.update(label=s["prefix_label"], info=s["prefix_info"]),
            gr.update(value=s["run_btn"]),
            gr.update(label=s["download_label"]),
            gr.update(label=s["preview_label"]),
        )

    ui_lang_radio.change(
        fn=_switch_ui_lang,
        inputs=ui_lang_radio,
        outputs=[
            ui_lang_state,
            hero_html, privacy_html,
            section_single_html, section_batch_html,
            req_html, eta_html, guilt_card, models_html, citation_html, footer_html,
            ui_lang_radio,
            sent_in, lang_single, single_btn, emo_out,
            file_in, lang_in, prefix_in, run_btn,
            out_file, preview,
        ],
    )


if __name__ == "__main__":
    demo.queue(max_size=10).launch()
