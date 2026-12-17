"""Find where the demo model is uncertain.

Run from the project root:  python -m src.find_uncertain

Part A: how often the "uncertain" rule triggers on the test sets, and what it does to accuracy.
Part B: single words that the demo model cannot classify firmly.
It reuses the model, the baseline and the rule from app/api.py, so results match the demo.
"""
import pathlib
import re
from collections import Counter

import numpy as np
import pandas as pd

from app.api import CONF_THRESHOLD, baseline, classifier, clean

PROC = pathlib.Path("data/processed")
OUT = pathlib.Path("data")
TOKEN = re.compile(r"[A-Za-z0-9\u0600-\u06FF]+")
WATCH = ["mhleh", "ma7leh", "m7leh", "mamsto", "bravo", "m3alem", "mallem", "malla", "mala"]


def xlmr_p_pos(texts):
    out = classifier(list(texts), top_k=None, truncation=True, max_length=128, batch_size=32)
    out = [o if isinstance(o, list) else [o] for o in out]
    return np.array([{s["label"]: s["score"] for s in item}["LABEL_1"] for item in out])


def tfidf_p_pos(texts):
    return baseline.predict_proba(list(texts))[:, 1]


def decide(p_x, p_b, threshold=CONF_THRESHOLD):
    """Same rule as the API: low confidence first, then disagreement."""
    confidence = np.maximum(p_x, 1 - p_x)
    low = confidence < threshold
    disagree = ~low & ((p_x >= 0.5) != (p_b >= 0.5))
    verdict = np.where(p_x >= 0.5, "positive", "negative").astype(object)
    reason = np.full(len(p_x), "", dtype=object)
    verdict[low | disagree] = "uncertain"
    reason[low] = "low_confidence"
    reason[disagree] = "models_disagree"
    return verdict, reason


def acc(correct, mask):
    return f"{correct[mask].mean():.4f}" if mask.any() else "n/a"


def evaluate(name):
    df = pd.read_csv(PROC / f"{name}.csv", keep_default_na=False, dtype={"text": str})
    texts = df["text"].map(clean)
    p_x, p_b = xlmr_p_pos(texts), tfidf_p_pos(texts)
    correct = (p_x >= 0.5).astype(int) == df["label"].to_numpy()

    print(f"\n=== {name}: n={len(df)}, XLM-R accuracy on all comments = {correct.mean():.4f}")
    print("threshold | uncertain share | accuracy when firm | accuracy when uncertain")
    for th in [0.6, 0.7, 0.8, 0.9]:
        verdict, _ = decide(p_x, p_b, th)
        unsure = verdict == "uncertain"
        print(f"{th:>9} | {100 * unsure.mean():14.1f}% | {acc(correct, ~unsure):>18} | {acc(correct, unsure):>23}")

    verdict, reason = decide(p_x, p_b)
    short = (texts.str.split().str.len() <= 2).to_numpy()
    print(f"At {CONF_THRESHOLD}: reasons = {dict(Counter(r for r in reason if r))}")
    print(f"Uncertain share, 1-2 word comments: {100 * (verdict[short] == 'uncertain').mean():.1f}% (n={short.sum()})"
          f" | 3+ words: {100 * (verdict[~short] == 'uncertain').mean():.1f}% (n={(~short).sum()})")

    res = pd.DataFrame({"text": df["text"], "label": df["label"], "p_pos_xlmr": p_x.round(3),
                        "p_pos_tfidf": p_b.round(3), "verdict": verdict, "reason": reason})
    res[res["verdict"] == "uncertain"].to_csv(OUT / f"uncertain_{name}.csv", index=False, encoding="utf-8-sig")
    print(f"Saved the uncertain comments to data/uncertain_{name}.csv")


def score_words(words):
    p_x, p_b = xlmr_p_pos(words), tfidf_p_pos(words)
    verdict, reason = decide(p_x, p_b)
    return p_x, p_b, verdict, reason


def uncertain_words(name, min_count, show=40):
    df = pd.read_csv(PROC / f"{name}.csv", keep_default_na=False, dtype={"text": str})
    counts, positive = Counter(), Counter()
    for text, label in zip(df["text"], df["label"]):
        for token in {t for t in TOKEN.findall(clean(text).lower()) if len(t) >= 2}:
            counts[token] += 1
            positive[token] += int(label)
    words = [w for w, c in counts.items() if c >= min_count]
    p_x, p_b, verdict, reason = score_words(words)
    res = pd.DataFrame({
        "word": words,
        "count": [counts[w] for w in words],
        "share_labeled_positive": [round(positive[w] / counts[w], 2) for w in words],
        "p_pos_xlmr": p_x.round(3), "p_pos_tfidf": p_b.round(3),
        "verdict": verdict, "reason": reason,
    }).sort_values("count", ascending=False)
    res.to_csv(OUT / f"uncertain_words_{name}.csv", index=False, encoding="utf-8-sig")
    unsure = res[res["verdict"] == "uncertain"]
    print(f"\n=== Words in {name} (seen at least {min_count} times): {len(res)} scored, "
          f"{len(unsure)} uncertain ({100 * len(unsure) / max(len(res), 1):.1f}%)")
    print("share_labeled_positive = share of comments containing the word that are labeled positive in this dataset")
    print(unsure.head(show).to_string(index=False))
    print(f"Saved all {len(res)} words to data/uncertain_words_{name}.csv")


def watch_list():
    p_x, p_b, verdict, reason = score_words([clean(w) for w in WATCH])
    print("\n=== Words you asked about (each scored alone)")
    for w, a, b, v, r in zip(WATCH, p_x, p_b, verdict, reason):
        print(f"{w:10} xlmr_positive={a:.2f} tfidf_positive={b:.2f} -> {v} {r}")


if __name__ == "__main__":
    watch_list()
    uncertain_words("tsac_train", min_count=5)
    uncertain_words("tunizi", min_count=3)
    evaluate("tsac_test")
    evaluate("tunizi")