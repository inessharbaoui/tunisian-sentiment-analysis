import re

from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import pipeline

app = FastAPI()
classifier = pipeline("text-classification", model="models/transformer")


class Comment(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def clean(text):
    # Keep identical to the cleaning in src/prepare_data.py
    text = text.replace("_x000D_", " ")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


@app.post("/predict")
def predict(comment: Comment):
    out = classifier(clean(comment.text), truncation=True, max_length=128)[0]
    label = "positive" if out["label"] == "LABEL_1" else "negative"
    return {"label": label, "score": out["score"]}
