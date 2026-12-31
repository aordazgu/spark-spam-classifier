"""Require a real Spark run, comparing every prediction and the tuning choices."""
from pathlib import Path
import hashlib
import json


def validate():
    spark = Path("work/spark")
    seq = Path("work/sequential")
    log = (spark / "execution.txt").read_text().strip()
    if "4 prediction partitions per job" not in log:
        raise ValueError("No evidence of four populated partitions")
    for name in ["predictions.csv", "selected.csv"]:
        result = (spark / name).read_bytes()
        if not result or result != (seq / name).read_bytes():
            raise ValueError(f"Spark/sequential mismatch for {name}")
    sample_hash = hashlib.sha256(Path("work/sample.tsv").read_bytes()).hexdigest()
    if sample_hash != json.loads(Path("output/sampling.json").read_text())["sample_sha256"]:
        raise ValueError("Wrong sample")
    data = (spark / "predictions.csv").read_bytes()
    if len(data.splitlines()) != 56001:
        raise ValueError("Incomplete prediction set")
    check = Path("output/verification.json")
    if check.exists() and hashlib.sha256(data).hexdigest() != json.loads(check.read_text())["sequential_sha256"]:
        raise ValueError("Prediction file differs from independently verified run")
    return (f"PASS. {log}.\n{len(data.splitlines())-1} prediction records and both k choices "
            f"match sequential Scala exactly.\nPrediction SHA-256 {hashlib.sha256(data).hexdigest()}\n")


if __name__ == "__main__":
    result = validate()
    Path("output/spark_status.txt").write_text(result)
    print(result)
