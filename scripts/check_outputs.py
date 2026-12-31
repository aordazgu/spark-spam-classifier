"""Fail on inconsistent totals, stale tables, mismatched choices or missing tests."""
import csv
import json
import hashlib
import math
from pathlib import Path
from statistics import median

OUT = Path("output")
WORK = Path("work")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(name):
    with (OUT / (name+".csv")).open() as f:
        return list(csv.DictReader(f))


def verify():
    audit = json.loads((OUT/"verification.json").read_text())
    digest = hashlib.sha256((WORK/"sequential/predictions.csv").read_bytes()).hexdigest()
    require(digest == audit["sequential_sha256"], "Changed predictions")
    require(audit["independent_prediction_matches"] == 56000 and audit["mismatches"] == 0,
            "Unexpected prediction count in this pinned experiment")
    for file, total, count in [("test",1600,6),("validation",1600,11),("folds",960,55)]:
        table = rows(file)
        require(len(table) == count, file)
        for row in table:
            tp,fp,tn,fn = (int(row[k]) for k in ["tp","fp","tn","fn"])
            require(tp+fp+tn+fn == total == int(row["n"]), "Wrong total")
            require(tp+fn == (454 if file=="folds" else 757), "Wrong prevalence")
            for metric, score in dict(accuracy=(tp+tn)/total, precision=tp/max(1,tp+fp),
                                      recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn)).items():
                require(math.isclose(float(row[metric]),score),metric)
    for name,k in audit["selected_k"].items():
        best = max((r for r in rows("validation") if r["model"]==name),
                   key=lambda r: (float(r["f1"]), -int(r["k"])))
        require(int(best["k"]) == k, "Selection mismatch")
    for r in rows("test"):
        if r["role"] == "fixed":
            continue
        for kind in ["tokens", "similarity"]:
            sub = [e for e in rows("errors") if e["model"]==r["model"] and kind in e["group"]]
            for m in ["fp","fn"]:
                require(sum(int(e[m]) for e in sub) == int(r[m]),"Error breakdown mismatch")
    for pair in rows("comparisons"):
        diff = int(pair["a_only_correct"]) - int(pair["b_only_correct"])
        require(math.isclose(float(pair["accuracy_delta"]),diff/1600),"Paired errors")
        require(0 <= float(pair["mcnemar_p"]) <= float(pair["holm_p"]) <= 1,"Invalid p")
    require(len(rows("performance")) == 4, "Missing profile")
    for r in rows("performance"):
        group = [e for e in rows("performance_runs") if r["model"]==e["model"]]
        require(len(group)==3,"Missing runtime")
        for field in ("wall_seconds","model_seconds","peak_rss_mib"):
            require(float(r["median_"+field]) == median(float(e[field]) for e in group),field)
    for chart in ["validation","errors"]:
        require((Path("images")/(chart+".svg")).stat().st_size > 1000, chart)
    require((OUT/"serialization.txt").read_text().startswith("4800 "), "Serialization check")
    pylog = (WORK/"python-tests.log").read_text()
    scalalog = (WORK/"scala-tests.log").read_text()
    require("Ran 10 tests" in pylog and "OK" in pylog and "22 Scala checks passed" in scalalog,
            "Run both test suites")
    msg = ("PASS. 22 Scala checks and 10 Python tests. All 56,000 prediction records matched.\n"
           "Rechecked confusion totals, scores, validation choices, error breakdowns, "
           "paired comparisons and 12 profiling runs.\n"
           "For Spark driver and RDD execution see spark_status.txt separately.\n")
    (OUT/"checks.txt").write_text(msg)
    print(msg)


if __name__ == "__main__":
    verify()
