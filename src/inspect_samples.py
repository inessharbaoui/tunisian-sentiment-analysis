import pathlib
import random

random.seed(42)
RAW = pathlib.Path("data/raw")

def read(path):
    return pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines()

files = {
    "TSAC train_pos": RAW / "TSAC/train_pos.txt",
    "TSAC train_neg": RAW / "TSAC/train_neg.txt",
    "TSAC test_pos": RAW / "TSAC/test_pos.txt",
    "TSAC test_neg": RAW / "TSAC/test_neg.txt",
    "TUNIZI": RAW / "TUNIZI/TUNIZI-Dataset.txt",
}

data = {name: read(p) for name, p in files.items()}

for name, lines in data.items():
    print(f"\n=== {name}: 10 random lines ===")
    for l in random.sample(lines, 10):
        print(repr(l))

print("\n=== Duplicates ===")
for name, lines in data.items():
    print(name, "duplicates:", len(lines) - len(set(lines)))

train = set(data["TSAC train_pos"]) | set(data["TSAC train_neg"])
test = set(data["TSAC test_pos"]) | set(data["TSAC test_neg"])
print("\nTSAC train/test overlap:", len(train & test))

both = set(data["TSAC train_pos"]) & set(data["TSAC train_neg"])
print("TSAC lines in both train_pos and train_neg:", len(both))