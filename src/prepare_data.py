import pathlib
import re

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
RAW = pathlib.Path("data/raw")
OUT = pathlib.Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)


def read(path):
    return pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines()


def clean(text):
    text = text.replace("_x000D_", " ")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def has_letters(text):
    return len(re.findall(r"[A-Za-z\u0600-\u06FF0-9]", text)) >= 2


def build(rows):
    df = pd.DataFrame(rows, columns=["text", "label"])
    df["text"] = df["text"].map(clean)
    df = df[df["text"].map(has_letters)].copy()
    df["key"] = df["text"].str.lower()
    conflict = df.groupby("key")["label"].nunique()
    conflict = set(conflict[conflict > 1].index)
    df = df[~df["key"].isin(conflict)]
    df = df.drop_duplicates(subset="key").reset_index(drop=True)
    return df, len(conflict)


def load_tsac(split):
    rows = [(t, 1) for t in read(RAW / f"TSAC/{split}_pos.txt")]
    rows += [(t, 0) for t in read(RAW / f"TSAC/{split}_neg.txt")]
    return rows


train_all, c_train = build(load_tsac("train"))
test, c_test = build(load_tsac("test"))

before = len(train_all)
train_all = train_all[~train_all["key"].isin(set(test["key"]))].reset_index(drop=True)
print("Removed from train (overlap with test):", before - len(train_all))
print("Conflicting labels dropped: train", c_train, "test", c_test)

train, val = train_test_split(
    train_all, test_size=0.1, stratify=train_all["label"], random_state=SEED
)

for name, df in [("tsac_train", train), ("tsac_val", val), ("tsac_test", test)]:
    df[["text", "label"]].to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")
    print(name, len(df), df["label"].value_counts().to_dict())

tun_rows = []
for line in read(RAW / "TUNIZI/TUNIZI-Dataset.txt"):
    if ";" not in line:
        continue
    lab, text = line.split(";", 1)
    tun_rows.append((text, 1 if lab.strip() == "1" else 0))

tunizi, c_tun = build(tun_rows)
tunizi[["text", "label"]].to_csv(OUT / "tunizi.csv", index=False, encoding="utf-8")
print("tunizi", len(tunizi), tunizi["label"].value_counts().to_dict(), "conflicts", c_tun)
print("TUNIZI texts also in TSAC train:", len(set(tunizi["key"]) & set(train_all["key"])))
print("TUNIZI texts also in TSAC test:", len(set(tunizi["key"]) & set(test["key"])))