"""Make a deterministic, class-stratified TSV from the original multiline CSV."""
import csv
import random
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)
rng = random.Random(42)
groups = {"Ham": [], "Spam": []}
with Path("data/spam_Emails_data.csv").open(encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        groups[row["label"]].append(" ".join(row["text"].split()))

# Sample without replacement. Keep empty texts so evaluation covers every row.
n_spam = round(8000 * len(groups["Spam"]) / sum(map(len, groups.values())))
sample = []
for label, n, test in [("Spam", n_spam, round(n_spam / 5)),
                       ("Ham", 8000 - n_spam, 1600 - round(n_spam / 5))]:
    for i, text in enumerate(rng.sample(groups[label], n)):
        sample.append(("test" if i < test else "train", label, text))
    print(label, len(groups[label]), "sample", n, "test", test)
rng.shuffle(sample)  # Avoid label-ordered tie breaks.
with Path("data/sample.tsv").open("w", encoding="utf8") as out:
    for record in sample:
        print(*record, sep="\t", file=out)
