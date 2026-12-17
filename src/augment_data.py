"""Spelling-variant augmentation for Arabizi (Latin-script) comments.

Run from the project root:  python src\\augment_data.py

What it does
- Adds modified copies of some TRAINING comments (same label). Validation and test files are never augmented.
- Rules (generic, not tied to one word):
  1. digit -> letter (7->h, 3->a, 5->kh, 9->q)
  2. drop one inner vowel
  3. both rules on the same word
  Example: ma7leh -> mhleh (rule 3).
- Builds perturbed copies of the test sets (tsac_test_perturbed.csv, tunizi_perturbed.csv) with a different
  seed, to measure robustness to spelling changes.
- Limit: the test perturbations use the same rule family as the training augmentation, so they measure
  robustness to these rules, not to every real-world spelling.
Outputs go to data/processed/.
"""
import pathlib
import random
import re

import pandas as pd

TRAIN_SEED = 42
TEST_SEED = 7
SHARE = 0.30   # share of Latin-only training rows that get one augmented copy
WORD_P = 0.40  # chance that an eligible word is changed inside a selected comment
PROC = pathlib.Path("data/processed")

DIGIT_TO_LETTER = {"7": "h", "3": "a", "5": "kh", "9": "q"}
VOWELS = "aeiou"
LATIN = re.compile(r"[A-Za-z]")
ARABIC = re.compile(r"[\u0600-\u06FF]")
WORD = re.compile(r"[A-Za-z0-9]+")


def is_latin_only(text):
    return bool(LATIN.search(text)) and not ARABIC.search(text)


def inner_vowels(word):
    return [i for i in range(1, len(word) - 1) if word[i].lower() in VOWELS]


def digit_positions(word):
    return [i for i, c in enumerate(word) if c in DIGIT_TO_LETTER]


def change_word(word, rng):
    """Return a changed spelling of the word, or the same word if no rule applies."""
    if len(word) < 4:
        return word
    ops = []
    if digit_positions(word):
        ops.append("digit")
    if inner_vowels(word):
        ops.append("vowel")
    if len(ops) == 2:
        ops.append("both")
    if not ops:
        return word
    op = rng.choice(ops)
    if op in ("digit", "both"):
        i = rng.choice(digit_positions(word))
        word = word[:i] + DIGIT_TO_LETTER[word[i]] + word[i + 1:]
    if op in ("vowel", "both"):
        pos = inner_vowels(word)
        if pos:
            i = rng.choice(pos)
            word = word[:i] + word[i + 1:]
    return word


def augment_text(text, rng):
    """Change some words in the text; try a few times so that at least one word changes."""
    for _ in range(6):
        new = WORD.sub(lambda m: change_word(m.group(0), rng) if rng.random() < WORD_P else m.group(0), text)
        if new != text:
            return new
    return text


def load(path):
    return pd.read_csv(path, keep_default_na=False, dtype={"text": str})


def main():
    rng = random.Random(TRAIN_SEED)
    train = load(PROC / "tsac_train.csv")

    # Texts that must never be created by augmentation: everything in the other files (validation, test, TUNIZI).
    blocked = set()
    for path in PROC.glob("*.csv"):
        if path.stem == "tsac_train" or path.stem.endswith("_aug") or "perturbed" in path.stem:
            continue
        df = load(path)
        if "text" in df.columns:
            blocked |= set(df["text"].str.lower().str.strip())
    seen = set(train["text"].str.lower().str.strip()) | blocked

    candidates = train[train["text"].map(is_latin_only)]
    chosen = candidates.sample(frac=SHARE, random_state=TRAIN_SEED)
    new_rows, examples = [], []
    for text, label in zip(chosen["text"], chosen["label"]):
        new = augment_text(text, rng)
        key = new.lower().strip()
        if new != text and key not in seen:
            seen.add(key)
            new_rows.append({"text": new, "label": label})
            if len(examples) < 5:
                examples.append((text, new))

    aug = pd.concat([train, pd.DataFrame(new_rows)], ignore_index=True)
    aug = aug.sample(frac=1, random_state=TRAIN_SEED).reset_index(drop=True)
    aug.to_csv(PROC / "tsac_train_aug.csv", index=False, encoding="utf-8")

    print(f"Original train: {len(train)} rows, positive share {train['label'].mean():.3f}")
    print(f"Latin-only train rows: {len(candidates)}; augmented copies added: {len(new_rows)}")
    print(f"New train file: {len(aug)} rows, positive share {aug['label'].mean():.3f} -> data/processed/tsac_train_aug.csv")
    print(f"Augmented rows containing 'mhleh': {sum('mhleh' in r['text'].lower() for r in new_rows)}")
    print("Examples (original -> augmented):")
    for a, b in examples:
        print(f"  {a[:70]}  ->  {b[:70]}")

    # Perturbed test sets, different seed, same rows and labels (only Latin-only rows can change).
    rng_test = random.Random(TEST_SEED)
    for name in ["tsac_test", "tunizi"]:
        df = load(PROC / f"{name}.csv")
        texts = [augment_text(t, rng_test) if is_latin_only(t) else t for t in df["text"]]
        changed = sum(a != b for a, b in zip(df["text"], texts))
        out = df.copy()
        out["text"] = texts
        out.to_csv(PROC / f"{name}_perturbed.csv", index=False, encoding="utf-8")
        print(f"{name}_perturbed.csv: {changed} of {len(df)} rows changed")


if __name__ == "__main__":
    main()
