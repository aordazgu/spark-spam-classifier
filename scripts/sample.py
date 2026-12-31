"""Create a deterministic split from the original CSV. Never publish work/."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import sys

RAW = Path("data/spam_Emails_data.csv")
EXPECTED = "e7f57b47676e456ebf9866dc1fd311a93e923458c76a22b6ea5c9439f4da58aa"
SEED = 369
STOP = set("""img src http https www com href nbsp quot gt lt amp html div span class
style width height border font color size table bgcolor cellpadding cellspacing align
valign mailto url org net edu""".split())
WORD = re.compile("[a-z]+")


def tokens(text):
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


def key(words):
    # Order-independent, but counts matter. Tokens contain only a-z.
    return hashlib.sha256(" ".join(sorted(words)).encode("ascii")).digest()


def records(path):
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != ["label", "text"]:
            raise ValueError("Expected label,text header")
        for i, row in enumerate(reader):
            if None in row or row["label"] not in {"Ham", "Spam"} or row["text"] is None:
                raise ValueError(f"Invalid CSV record {i}")
            yield i, row["label"], " ".join(row["text"].split())


def assign(groups):
    rng = random.Random(SEED)
    rows = []
    for label, total in [("Spam", 3784), ("Ham", 4216)]:
        side = round(total / 5)
        for i, row in enumerate(rng.sample(groups[label], total)):
            split = "test" if i < side else "validation" if i < 2 * side else "train"
            fold = (i - 2 * side) % 5 if split == "train" else -1
            rows.append((row, split, fold, label))
    rng.shuffle(rows)
    return rows


def build():
    with RAW.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != EXPECTED:
        raise ValueError("CSV differs from the verified input. Check the source and file version.")
    by_label = {"Spam": [], "Ham": []}
    keys, first, conflicts = [], {}, set()
    for i, label, text in records(RAW):
        by_label[label].append(i)
        words = tokens(text)
        k = key(words) if words else None
        keys.append(k)
        if k is not None and first.setdefault(k, (i, label))[1] != label:
            conflicts.add(k)
    # Recreate the earlier GitHub sampler in its original label order.
    rng = random.Random(42)
    old = rng.sample(by_label["Spam"], 3784) + rng.sample(by_label["Ham"], 4216)
    prior = {keys[i] for i in old}
    eligible = {"Spam": [], "Ham": []}
    for k, (i, label) in first.items():
        if k not in conflicts and k not in prior:
            eligible[label].append(i)
    rows = assign(eligible)
    selected = {row[0] for row in rows}
    chosen = {keys[i] for i in selected}
    if len(chosen) != 8000 or chosen & (prior | conflicts | {None}):
        raise ValueError("Duplicate, prior-sample, ambiguous or empty document")
    texts = {i: text for i, _, text in records(RAW) if i in selected}
    work = Path("work")
    work.mkdir(exist_ok=True)
    sample = work / "sample.tsv"
    with sample.open("w", encoding="utf8", newline="") as f:
        for j, (i, split, fold, label) in enumerate(rows):
            print(j, split, fold, label, texts[i], sep="\t", file=f)
    summary = {
        "source_sha256": digest, "seed": SEED, "source_rows": len(keys),
        "source_labels": {label: len(ids) for label, ids in by_label.items()},
        "empty_rows_excluded": keys.count(None),
        "unique_nonempty_bags": len(first),
        "conflicting_bags_excluded": len(conflicts),
        "prior_unambiguous_nonempty_bags_excluded": len(prior - conflicts - {None}),
        "eligible_unique": {label: len(ids) for label, ids in eligible.items()},
        "split": {s: dict(Counter(label for _, part, _, label in rows if s == part))
                  for s in ["train", "validation", "test"]},
        "training_folds": [dict(Counter(label for _, _, fold, label in rows if fold == n))
                           for n in range(5)],
        "unique_bags_in_sample": len(chosen), "shared_with_previous_sample": len(chosen & prior),
        "sample_sha256": hashlib.sha256(sample.read_bytes()).hexdigest()
    }
    Path("output").mkdir(exist_ok=True)
    Path("output/sampling.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build()
