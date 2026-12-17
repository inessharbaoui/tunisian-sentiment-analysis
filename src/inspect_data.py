import pathlib, re
def stats(path): L = pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines(); return len(L), sum(bool(re.search("[\u0600-\u06FF]", l)) for l in L), sum(bool(re.search("[A-Za-z]", l)) for l in L)
for name in ["train_pos", "train_neg", "test_pos", "test_neg"]: print(name, stats("data/raw/TSAC/" + name + ".txt"))
print("TUNIZI", stats("data/raw/TUNIZI/TUNIZI-Dataset.txt"))
