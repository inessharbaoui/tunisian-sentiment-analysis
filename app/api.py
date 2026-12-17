"""Sentiment API for Tunisian comments.

Run from the project root:  uvicorn app.api:app --port 8000
"""
import re
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline

MODEL_DIR = "models/transformer"
BASELINE_PATH = Path("models/baseline_tfidf_lr.joblib")
CONF_THRESHOLD = 0.70  # below this, the answer is shown as "uncertain" (design choice, not tuned)
MAX_CHARS = 1000

app = FastAPI(title="Tunisian sentiment API")
classifier = pipeline("text-classification", model=MODEL_DIR)
baseline = joblib.load(BASELINE_PATH) if BASELINE_PATH.exists() else None


class Item(BaseModel):
    text: str


def clean(text):
    """Same cleaning as src/prepare_data.py, so inputs match the training format."""
    text = text.replace("_x000D_", " ")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def side(p_positive):
    return "positive" if p_positive >= 0.5 else "negative"


@app.get("/health")
def health():
    return {"status": "ok", "baseline_loaded": baseline is not None}


@app.post("/predict")
def predict(item: Item):
    text = clean(item.text)[:MAX_CHARS]
    if len(re.findall(r"[A-Za-z\u0600-\u06FF0-9]", text)) < 2:
        raise HTTPException(status_code=422, detail="Text is too short or has no letters.")

    scores = classifier(text, top_k=None, truncation=True, max_length=128)
    if scores and isinstance(scores[0], list):  # some versions nest the list
        scores = scores[0]
    p_pos = {s["label"]: s["score"] for s in scores}["LABEL_1"]  # 1 = positive, 0 = negative
    label = side(p_pos)
    confidence = max(p_pos, 1 - p_pos)

    second = None
    if baseline is not None:
        b_pos = float(baseline.predict_proba([text])[0][1])
        second = {"label": side(b_pos), "p_positive": b_pos}

    verdict, reason = label, None
    if confidence < CONF_THRESHOLD:
        verdict, reason = "uncertain", "low_confidence"
    elif second is not None and second["label"] != label:
        verdict, reason = "uncertain", "models_disagree"

    return {
        "verdict": verdict,        # positive | negative | uncertain
        "reason": reason,          # low_confidence | models_disagree | null
        "label": label,            # the model's lean, even when uncertain
        "score": confidence,       # confidence in that lean
        "p_positive": p_pos,
        "p_negative": 1 - p_pos,
        "baseline": second,        # second opinion, or null if the file is missing
    }
