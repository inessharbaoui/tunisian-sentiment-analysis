import pathlib, re, collections
def kind(l): a = bool(re.search("[\u0600-\u06FF]", l)); b = bool(re.search("[A-Za-z]", l)); return "mixed" if a and b else "arabic" if a else "latin" if b else "other"
for f in ["TSAC/train_pos", "TSAC/train_neg", "TSAC/test_pos", "TSAC/test_neg", "TUNIZI/TUNIZI-Dataset"]: print(f, dict(collections.Counter(kind(l) for l in pathlib.Path("data/raw/" + f + ".txt").read_text(encoding="utf-8", errors="replace").splitlines())))
