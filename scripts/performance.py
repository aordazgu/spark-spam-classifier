"""Isolated model processes. CPU/thread and memory limits are local to the machine."""
from pathlib import Path
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import platform

WORK = Path("work")
OUT = Path("output")


def worker(name):
    from analysis import load, vectors, weighted, reference_model, threadpool_limits, np
    with threadpool_limits(limits=1):
        x, y, part, _ = load()
        train, test = np.where(part != "test")[0], np.where(part == "test")[0]
        start = time.perf_counter()
        a, b = weighted(*vectors(x, train, test))
        pred = reference_model(name).fit(a, y[train]).predict(b)
        print("SECONDS", time.perf_counter() - start)
        print("PRED", "".join(map(str, pred)))


def measure(cmd):
    # wait4 measures a single process instead of a cumulative maximum over all children.
    with tempfile.TemporaryFile() as log:
        start = time.perf_counter()
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            wall = time.perf_counter() - start
        log.seek(0)
        lines = log.read().decode("utf-8").splitlines()
        if proc.returncode:
            raise RuntimeError("\n".join(lines[-12:]))
    seconds = float(next(line.split()[1] for line in lines if line.startswith("SECONDS ")))
    bits = next(line.split()[1] for line in lines if line.startswith("PRED "))
    peak = usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    if peak <= 0 or seconds <= 0 or wall < seconds:
        raise ValueError("Invalid timing or peak RSS")
    return bits, dict(model_seconds=seconds, wall_seconds=wall, peak_rss_mib=peak)


def main():
    from analysis import BASELINES, save, np
    settings = json.loads((OUT/"verification.json").read_text())["selected_k"]
    expected = np.load(WORK/"test.npz")
    cp = (WORK/"classpath.txt").read_text().strip()
    rows = []
    for i in range(3):
        for model in list(settings) + BASELINES:
            if model in settings:
                cmd = ["java", "-Xmx3G", "-cp", cp, "SpamClassifier", "profile", model, str(settings[model])]
            else:
                cmd = [sys.executable, __file__, "--worker", model]
            bits, measurements = measure(cmd)
            if bits != "".join(map(str, expected[model])):
                raise ValueError("Mismatched predictions in profiling run")
            row = dict(model=model, run=i+1, **measurements)
            print(row, flush=True)
            rows.append(row)
    save(OUT/"performance_runs.csv", rows)
    summary = []
    for model in list(settings) + BASELINES:
        entry = dict(model=model, platform=platform.system()+" "+platform.machine(), runs=3)
        for key in ["model_seconds","wall_seconds","peak_rss_mib"]:
            entry["median_"+key] = statistics.median(r[key] for r in rows if r["model"] == model)
        summary.append(entry)
    save(OUT/"performance.csv", summary)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        main()
