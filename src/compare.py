import json
import pathlib
import re

import joblib
import pandas as pd
from sklearn.metrics import f1_score

PROC = pathlib.Path("data/processed")
RES = pathlib.Path("results")


def key(text):
    """Same rule as train_transformer.py: ignore case, punctuation, emoji, repeated characters."""
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[\W_]+", "", text.lower()))


def load(name):
    return pd.read_csv(PROC / f"{name}.csv", keep_default_na=False, dtype={"text": str})


model = joblib.load("models/baseline_tfidf_lr.joblib")
train = load("tsac_train")
test = load("tsac_test")
tunizi = load("tunizi")

train_keys = {key(t) for t in train["text"]} - {""}
strict = test[~test["text"].map(key).isin(train_keys)]

tm = json.loads((RES / "transformer_metrics.json").read_text(encoding="utf-8"))
print("Strict test size:", len(strict), "| transformer run reported:", tm["tsac_test_no_near_dup_n"])


def base_f1(df):
    return f1_score(df["label"], model.predict(df["text"]), average="macro")


rows = [
    ("TSAC test", len(test), base_f1(test), tm["tsac_test_macro_f1"]),
    ("TSAC test without train near-duplicates", len(strict), base_f1(strict), tm["tsac_test_no_near_dup_macro_f1"]),
    ("TUNIZI", len(tunizi), base_f1(tunizi), tm["tunizi_macro_f1"]),
]

lines = []
for name, n, b, t in rows:
    lines.append(f"- {name} (n={n}): baseline {b:.4f} | XLM-R {t:.4f} | difference {b - t:+.4f}")

out = "# Model comparison (macro F1)\n\n" + "\n".join(lines) + "\n"
(RES / "comparison.md").write_text(out, encoding="utf-8")
print("\n" + out)