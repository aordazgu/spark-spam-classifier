"""Check Scala against brute-force cosine, then evaluate the prespecified models."""
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import normalize
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits
from sample import tokens, key

OUT = Path("output")
WORK = Path("work")
SEQ = WORK / "sequential"
GRID = [1, 3, 5, 9]
METHODS = ["BoW", "TF-IDF"]
BASELINES = ["Naive Bayes", "Logistic regression"]


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load():
    sample = WORK / "sample.tsv"
    digest = hashlib.sha256(sample.read_bytes()).hexdigest()
    if digest != json.loads((OUT / "sampling.json").read_text())["sample_sha256"]:
        raise ValueError("Sample file changed")
    x, y, part, folds = [], [], [], []
    seen = set()
    for i, row in enumerate(sample.read_text(encoding="utf8").splitlines()):
        row_id, split, fold, label, text = row.split("\t")
        terms = tokens(text)
        k = key(terms)
        if i != int(row_id) or not terms or k in seen or label not in {"Spam", "Ham"}:
            raise ValueError(f"Invalid or repeated document at {i}")
        seen.add(k)
        x.append(Counter(terms))
        y.append(int(label == "Spam"))
        part.append(split)
        folds.append(int(fold))
    if Counter(part) != {"train": 4800, "validation": 1600, "test": 1600}:
        raise ValueError("Wrong split")
    return x, np.array(y), np.array(part), np.array(folds)


def vectors(x, train, query):
    v = DictVectorizer()
    a = v.fit_transform(x[i] for i in train)
    b = v.transform(x[i] for i in query)
    return a, b


def weighted(a, b):
    # Use the same unsmoothed log(N/df) and L2 scaling as Scala.
    idf = np.log(a.shape[0] / a.getnnz(axis=0))
    return normalize(a.multiply(idf)), normalize(b.multiply(idf))


def brute(a, b, y, ks):
    """Stable sort by decreasing dot product, then by input position."""
    result = {k: [] for k in ks}
    closest = []
    for start in range(0, b.shape[0], 100):
        sim = (b[start:start+100] @ a.T).toarray()
        closest.extend(sim.max(axis=1))
        indices = np.argsort(-sim, kind="stable")[:, :max(ks)]
        valid = np.take_along_axis(sim, indices, axis=1) > 0
        votes = np.cumsum((2 * y[indices] - 1) * valid, axis=1)
        for k in ks:
            v = votes[:, k - 1]
            result[k].extend(np.where(v == 0, int(y.mean() > .5), v > 0))
    return {k: np.asarray(v, dtype=int) for k, v in result.items()}, np.array(closest)


def reference_model(name):
    if name == BASELINES[0]:
        return MultinomialNB(alpha=1.0)
    if name == BASELINES[1]:
        return LogisticRegression(C=1., max_iter=500, random_state=369)
    raise ValueError(name)


def metrics(y, p):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p, labels=[0, 1]).ravel())
    return dict(n=len(y), tp=tp, fp=fp, tn=tn, fn=fn, accuracy=(tp+tn)/len(y),
                precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f1=2*tp/max(1, 2*tp+fp+fn))


def paired(y, a, b):
    """a minus b. Exact two-sided McNemar and paired percentile interval."""
    d = (a == y).astype(int) - (b == y).astype(int)
    wins, losses = int(sum(d > 0)), int(sum(d < 0))
    p = binomtest(wins, wins+losses).pvalue if wins+losses else 1.
    # Resampling the three paired outcome categories is equivalent to resampling rows.
    samples = np.random.default_rng(369).multinomial(len(y),
        [wins/len(y), losses/len(y), 1-(wins+losses)/len(y)], size=20000)
    lo, hi = np.quantile((samples[:,0]-samples[:,1])/len(y), [.025, .975])
    return dict(a_only_correct=wins, b_only_correct=losses, accuracy_delta=d.mean(),
                ci_low=lo, ci_high=hi, mcnemar_p=p)


def holm(rows):
    running = 0
    for i, row in enumerate(sorted(rows, key=lambda r: r["mcnemar_p"])):
        running = max(running, min(1., (len(rows)-i)*row["mcnemar_p"]))
        row["holm_p"] = running


def errors(y, preds, lengths, closest):
    rows = []
    bins = [("1-49 tokens", lengths < 50), ("50-199 tokens", (lengths >= 50) & (lengths < 200)),
            ("200+ tokens", lengths >= 200), ("TF-IDF similarity <0.95", closest < .95),
            ("TF-IDF similarity >=0.95", closest >= .95)]
    for name, p in preds.items():
        for group, mask in bins:
            if not mask.any():
                continue
            m = metrics(y[mask], p[mask])
            ham, spam = m["tn"]+m["fp"], m["tp"]+m["fn"]
            rows.append(dict(model=name, group=group, ham=ham, spam=spam,
                             fp=m["fp"], fn=m["fn"], fpr=m["fp"]/ham if ham else "",
                             fnr=m["fn"]/spam if spam else "", accuracy=m["accuracy"]))
    return rows


def read_scala():
    rows = defaultdict(dict)
    with (SEQ/"predictions.csv").open() as f:
        for stage, model, k, i, truth, pred in list(csv.reader(f))[1:]:
            group = rows[stage, model, int(k)]
            if int(i) in group or {truth,pred} - {"Spam", "Ham"}:
                raise ValueError("Duplicate ID or unknown label")
            group[int(i)] = (int(truth == "Spam"), int(pred == "Spam"))
    return rows


def analyze():
    x, y, part, folds = load()
    raw = read_scala()
    nchecked = 0
    cv, valid, final, test_predictions, vocab = [], [], [], {}, {}
    selected, fixed = {}, {}
    with (SEQ/"selected.csv").open() as f:
        choices = {r["model"]: int(r["k"]) for r in csv.DictReader(f)}
    for stage in [f"fold{i}" for i in range(5)] + ["validation", "test"]:
        if stage.startswith("fold"):
            fold = int(stage[-1])
            train, query = np.where((part == "train") & (folds != fold))[0], np.where(folds == fold)[0]
            if len(query) != 960 or not all(part[query] == "train"):
                raise ValueError("Invalid fold")
        else:
            train = np.where(part == "train" if stage == "validation" else part != "test")[0]
            query = np.where(part == stage)[0]
        if np.intersect1d(train, query).size:
            raise ValueError("Overlapping splits")
        a, b = vectors(x, train, query)
        vocab[stage] = a.shape[1]
        wa, wb = weighted(a,b)
        target = cv if stage.startswith("fold") else valid if stage == "validation" else final
        for name, left, right in [("BoW", normalize(a), normalize(b)), ("TF-IDF", wa, wb)]:
            ks = GRID if stage != "test" else sorted({selected[name], 5})
            results, nearest = brute(left, right, y[train], ks)
            for k, p in results.items():
                received = raw.pop((stage,name,k))
                if set(received) != set(query):
                    raise ValueError("Incorrect query IDs")
                bad = [int(i) for i, pred in zip(query, p) if received[i] != (y[i], pred)]
                if bad:
                    raise ValueError(f"Scala mismatch {stage}, {name}, k={k}: {len(bad)} {bad[:5]}")
                nchecked += len(p)
                role = "selected" if stage == "test" and k == selected[name] else (
                    "fixed" if stage == "test" else "candidate")
                target.append(dict(stage=stage, model=name, k=k, role=role, **metrics(y[query], p)))
                if stage == "test" and k == 5:
                    fixed[name] = p
                if stage == "test" and k == selected[name]:
                    test_predictions[name] = p
            if stage == "validation":
                selected[name] = max(ks, key=lambda k: (f1_score(y[query],results[k]), -k))
                if selected[name] != choices[name]:
                    raise ValueError("Selection mismatch")
        for name in BASELINES + ["Majority"]:
            if name == "Majority":
                p = np.full(len(query), int(y[train].mean() > .5))
            else:
                p = reference_model(name).fit(wa, y[train]).predict(wb)
            target.append(dict(stage=stage, model=name, k="", role="reference", **metrics(y[query], p)))
            if stage == "test":
                test_predictions[name] = p
        print(stage, "matched", nchecked, "cumulative Scala predictions", flush=True)
    if raw:
        raise ValueError("Unexpected Scala records")
    truth = y[query]
    lengths = np.array([sum(x[i].values()) for i in query])
    pairs = [("TF-IDF","BoW"), ("Logistic regression","TF-IDF"), ("Naive Bayes","TF-IDF")]
    comparisons = [dict(a=m, b=n, **paired(truth,test_predictions[m],test_predictions[n])) for m,n in pairs]
    # Secondary like-for-like comparison isolates the change in weighting at k=5.
    comparisons.append(dict(a="TF-IDF k=5",b="BoW k=5",
                            **paired(truth, fixed["TF-IDF"], fixed["BoW"])))
    holm(comparisons)
    summary = []
    for name,k in dict.fromkeys((r["model"],r["k"]) for r in cv):
        group = [r for r in cv if (r["model"],r["k"]) == (name,k)]
        row = dict(model=name,k=k,folds=len(group))
        for metric in ["accuracy","precision","recall","f1"]:
            values = [r[metric] for r in group]
            row[metric+"_mean"], row[metric+"_sd"] = np.mean(values),np.std(values,ddof=1)
        summary.append(row)
    for file, rows in [("folds",cv), ("cross_validation",summary), ("validation",valid),
                       ("test",final), ("comparisons",comparisons),
                       ("errors",errors(truth,test_predictions,lengths,nearest))]:
        save(OUT/(file+".csv"), rows)
    np.savez(WORK/"test.npz", actual=truth, **test_predictions)
    checks = dict(independent_prediction_matches=nchecked, mismatches=0, selected_k=selected,
                  vocabularies=vocab, test_without_positive_similarity=int(sum(nearest == 0)),
                  test_with_tfidf_similarity_at_least_095=int(sum(nearest >= .95)),
                  sequential_sha256=hashlib.sha256((SEQ/"predictions.csv").read_bytes()).hexdigest())
    (OUT/"verification.json").write_text(json.dumps(checks,indent=2)+"\n")
    print((OUT/"test.csv").read_text())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        analyze()
