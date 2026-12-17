import json
import pathlib

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline, make_union

PROC = pathlib.Path("data/processed")
RES = pathlib.Path("results")
RES.mkdir(exist_ok=True)
pathlib.Path("models").mkdir(exist_ok=True)


def load(name):
    return pd.read_csv(PROC / f"{name}.csv", keep_default_na=False, dtype={"text": str})


train, val, test, tunizi = (load(n) for n in ["tsac_train", "tsac_val", "tsac_test", "tunizi"])


def make_model(C):
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
    )
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    return make_pipeline(features, clf)


best_c, best_f1 = None, -1
for C in [0.1, 0.3, 1, 3, 10]:
    model = make_model(C).fit(train["text"], train["label"])
    f1 = f1_score(val["label"], model.predict(val["text"]), average="macro")
    print(f"C={C}  val macro F1={f1:.4f}")
    if f1 > best_f1:
        best_c, best_f1 = C, f1

print("Best C:", best_c)
model = make_model(best_c).fit(train["text"], train["label"])
joblib.dump(model, "models/baseline_tfidf_lr.joblib")

metrics = {"best_C": best_c, "val_macro_f1": best_f1}

for name, df in [("tsac_test", test), ("tunizi", tunizi)]:
    pred = model.predict(df["text"])
    f1 = f1_score(df["label"], pred, average="macro")
    metrics[f"{name}_macro_f1"] = f1
    metrics[f"{name}_n"] = len(df)
    print(f"\n=== {name} (n={len(df)}) macro F1={f1:.4f} ===")
    print(classification_report(df["label"], pred, target_names=["negative", "positive"], digits=4))
    cm = confusion_matrix(df["label"], pred)
    print(cm)
    disp = ConfusionMatrixDisplay(cm, display_labels=["negative", "positive"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"TF-IDF + LR baseline: {name}")
    plt.savefig(RES / f"baseline_cm_{name}.png", dpi=150, bbox_inches="tight")
    plt.close()
    if name == "tsac_test":
        err = df.copy()
        err["pred"] = pred
        err[err["label"] != err["pred"]].to_csv(
            PROC / "baseline_test_errors.csv", index=False, encoding="utf-8"
        )

with open(RES / "baseline_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
print("\nSaved:", metrics)