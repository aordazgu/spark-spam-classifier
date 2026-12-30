# Email Spam Classification with Apache Spark and Scala

**Scala · Apache Spark · Text classification · Python benchmarks**

Does weighting uncommon words help a nearest-neighbor classifier detect spam? This experiment compares raw word counts with TF-IDF on the same 1,600 held-out messages. Spam is the positive class.

## Key findings

At **k = 5**, TF-IDF caught **54 more spam messages** and flagged **51 fewer legitimate emails** than raw counts. Logistic regression had the highest F1 among the reference models tested.

![TF-IDF beats raw counts at all four neighborhood sizes. Both models have their highest F1 at k = 1.](images/results.svg)

## Data and methods

The [Kaggle dataset](https://www.kaggle.com/datasets/meruvulikith/190k-spam-ham-email-dataset-for-classification) contains 193,852 emails. A [seeded sampler](scripts/sample.py) reads multiline CSV records, selects 8,000 emails without replacement (3,784 spam) and preserves class proportions across 6,400 training and 1,600 test messages.

The [Scala pipeline](src/main/scala/) cleans tokens, builds a vocabulary of 67,542 training terms and estimates IDF on training documents only. An inverted index finds cosine neighbors with positive similarity. Equal scores follow seeded sample order. Tied votes and messages without matching terms use the training majority. Even empty documents retain their IDs.

Spark distributes preprocessing and test predictions, broadcasting the training index. A sequential mode uses the same Scala classifier without starting Spark. The [Python benchmarks](scripts/benchmarks.py) use scikit-learn's default TF-IDF tokenizer on the same split, so model and preprocessing both differ.

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Always legitimate | 52.69% | 0.00% | 0.00% | 0.0000 |
| Word counts, k = 5 | 84.13% | 83.49% | 82.83% | 0.8316 |
| TF-IDF, k = 5 | 90.69% | 90.32% | 89.96% | 0.9014 |
| Multinomial Naive Bayes | 91.50% | 99.21% | 82.69% | 0.9020 |
| Logistic regression | 95.50% | 94.31% | 96.30% | 0.9529 |

**TF-IDF confusion matrix at k = 5**

| Actual ↓ / Predicted → | Spam | Legitimate |
|---|---:|---:|
| Spam | 681 | 76 |
| Legitimate | 73 | 770 |

Both representations scored highest at k = 1. The gap widened as the number of neighbors increased.

[Scala metrics and counts](output/metrics.txt) · [Python benchmarks](output/benchmarks.txt)

The reported Scala run used **sequential mode**. Indexing and prediction took 3.18 seconds for counts and 2.39 seconds for TF-IDF in one local run. These timings depend on hardware and JVM warm-up. They do not measure cluster speedup.

## Interpretation and limitations

Logistic regression merits further testing for a general filter. Naive Bayes had higher precision when false alarms were especially costly, but missed more spam. Choose a threshold on validation data before deployment.

The k comparison is exploratory. Use a fresh test set after tuning. A random split may share near-duplicates across partitions. The sampler, driver and executors need enough memory for local data or the training index. The new pipeline checks all 1,600 predictions. The original run counted 1,599, and its exact missing message cannot be recovered from aggregate logs.

## Reproduce the analysis

Use Python 3.13, JDK 8 and sbt. [build.sbt](build.sbt) pins Scala 2.11.8 and Spark 2.4.8 for the original course environment. Run from the repository root. Download the Kaggle CSV into `data/spam_Emails_data.csv` after creating the directory.

```bash
python3 scripts/sample.py
sbt -J-Xmx3G "run --sequential"
# Alternatively, run the Spark path on a machine allowing local sockets
sbt -J-Xmx3G run
```

Each run replaces `output/metrics.txt`. To run the optional Python comparisons on the same sample:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/benchmarks.py
```

To redraw the F1 curves with Matplotlib, install the dependencies in `requirements.txt` and run [`python scripts/plot_results.py`](scripts/plot_results.py). The script reads the saved scores in `output/metrics.txt`.

## Project background

Cal Poly SLO · CSC 369 · Arturo Ordaz-Gutiérrez. The [original report and slides](reports/) and [original output](reports/original-output.txt) document an earlier experiment with a different sample and preprocessing. The tables above use the revised pipeline.
