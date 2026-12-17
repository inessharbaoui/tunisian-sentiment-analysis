"""Fine-tune XLM-R on the fixed TSAC splits. Run on a GPU (Colab or Kaggle)."""
import json
import re

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments,
                          set_seed)

MODEL = "xlm-roberta-base"
SEED, EPOCHS, BATCH = 42, 3, 32
set_seed(SEED)

data = {n: pd.read_csv(f"{n}.csv", dtype={"text": str})
        for n in ["tsac_train", "tsac_val", "tsac_test", "tunizi"]}
tok = AutoTokenizer.from_pretrained(MODEL)


def encode(df):
    ds = Dataset.from_pandas(df[["text", "label"]], preserve_index=False)
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=128),
                  batched=True, remove_columns=["text"])


def metrics(p):
    return {"macro_f1": f1_score(p.label_ids, p.predictions.argmax(-1), average="macro")}


def key(text):
    """Ignore case, punctuation, emoji and repeated characters."""
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[\W_]+", "", text.lower()))


enc = {n: encode(df) for n, df in data.items()}
steps = int(np.ceil(len(data["tsac_train"]) / BATCH)) * EPOCHS
args = TrainingArguments(
    output_dir="checkpoints", num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH, per_device_eval_batch_size=64,
    learning_rate=2e-5, weight_decay=0.01, warmup_steps=steps // 10,
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="macro_f1",
    fp16=True, seed=SEED, report_to="none")
trainer = Trainer(
    model=AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2),
    args=args, train_dataset=enc["tsac_train"], eval_dataset=enc["tsac_val"],
    processing_class=tok, data_collator=DataCollatorWithPadding(tok),
    compute_metrics=metrics)
trainer.train()

train_keys = {key(t) for t in data["tsac_train"]["text"]} - {""}
results = {"model": MODEL, "val_macro_f1": trainer.evaluate()["eval_macro_f1"]}
for name in ["tsac_test", "tunizi"]:
    df = data[name].copy()
    df["pred"] = trainer.predict(enc[name]).predictions.argmax(-1)
    results[f"{name}_macro_f1"] = f1_score(df.label, df.pred, average="macro")
    print(name)
    print(classification_report(df.label, df.pred, digits=4))
    print(confusion_matrix(df.label, df.pred))
    df[df.label != df.pred].to_csv(f"errors_{name}.csv", index=False)
    if name == "tsac_test":
        strict = df[~df.text.map(key).isin(train_keys)]
        results["tsac_test_no_near_dup_macro_f1"] = f1_score(
            strict.label, strict.pred, average="macro")
        results["tsac_test_no_near_dup_n"] = len(strict)

trainer.save_model("model")
with open("transformer_metrics.json", "w") as f:
    json.dump(results, f, indent=2)
print(results)
