"""Optional reference models on the same split with sklearn's default tokenizer."""
from pathlib import Path
from time import perf_counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB

rows = [line.split("\t", 2) for line in Path("data/sample.tsv").read_text().splitlines()]
train, test = [[(text, label == "Spam") for part, label, text in rows if part == split]
               for split in ("train", "test")]
x, y = zip(*train)
xt, yt = zip(*test)
vec = TfidfVectorizer()
a = vec.fit_transform(x)
b = vec.transform(xt)
for model in (MultinomialNB(), LogisticRegression(max_iter=500, random_state=42)):
    start = perf_counter()
    pred = model.fit(a, y).predict(b)
    print(type(model).__name__, "accuracy, precision, recall, F1",
          *[round(m(yt, pred), 4) for m in (accuracy_score, precision_score, recall_score, f1_score)],
          "fit + predict seconds", round(perf_counter() - start, 3))
