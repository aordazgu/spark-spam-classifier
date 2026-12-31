# Spam email classification with Scala and Apache Spark

CSC 369 · Cal Poly San Luis Obispo · Arturo Ordaz-Gutiérrez

Does inverse document frequency help a cosine nearest-neighbor classifier recognize spam? On 1,600 held-out emails, TF-IDF reduced errors from **232 to 163** compared with word counts when each model used its validation-selected k. Most of the gain came from fewer false alarms.

[Report (PDF)](reports/CSC369-Spam-Classification-Report.pdf) · [Presentation (PDF)](presentation/CSC369-Spam-Classification-Slides.pdf) · [Word](reports/CSC369-Spam-Classification-Report.docx) · [PowerPoint](presentation/CSC369-Spam-Classification-Slides.pptx)

## Test results

Spam is positive. Each model scored the same 757 spam and 843 legitimate emails. The final fit used 6,400 development emails. Precision, recall and F1 refer to spam.

| Model | Accuracy | Precision | Recall | F1 | False alarms | Missed spam |
|---|---:|---:|---:|---:|---:|---:|
| Always legitimate | 52.69% | 0.00% | 0.00% | 0.0000 | 0 | 757 |
| Word counts, k = 1 | 85.50% | 81.82% | 89.17% | 0.8534 | 150 | 82 |
| TF-IDF, k = 5 | 89.81% | 89.60% | 88.77% | 0.8918 | 78 | 85 |
| Multinomial Naive Bayes | 92.50% | 98.48% | 85.47% | 0.9151 | 10 | 110 |
| Logistic regression | 95.94% | 94.59% | 96.96% | 0.9576 | 42 | 23 |

![False alarms and missed spam for four fitted models](images/errors.svg)

The tuned TF-IDF classifier flagged **72 fewer legitimate messages** while missing **three more spam emails**. Logistic regression made the fewest total errors. Naive Bayes produced only 10 false alarms but missed 110 spam emails. The benchmark models use the same cleaned tokens and TF-IDF definition as Scala.

**Fixed-k comparison.** At k = 5, word counts reached 82.69% accuracy and TF-IDF reached 89.81%. Holding k fixed isolates the weighting change. TF-IDF made 114 fewer errors, a gain of 7.125 percentage points. See [test counts](output/test.csv) for both comparisons.

## Experiment design

1. [Read the multiline source CSV](scripts/sample.py) and verify its SHA-256. Lowercase the text, extract sequences of a–z and remove 34 HTML and web terms. Keep short words. Exclude empty messages, collapse identical word-count maps, remove groups with conflicting labels and exclude matches to the previous seed-42 GitHub sample.
2. Draw 8,000 unique emails with seed 369 and the same approximate spam share as the source. Use 4,800 for training, 1,600 for validation and 1,600 for the final test. The [sampling log](output/sampling.json) records exclusions, split sizes and file checksums.
3. Run five stratified folds **inside training only**. Each fold fits on 3,840 emails and evaluates on 960. Relearn all corpus statistics in every fit. Folds measure stability. Choose k from 1, 3, 5 and 9 by highest spam F1 on the separate validation set, breaking ties toward the smaller k.
4. Lock both settings, combine training and validation, and refit. The final vocabulary has 68,614 terms. Fit k = 5 as a fixed course reference as well. Keep the test labels out of selection and fitting.
5. Compare every Scala prediction with an independent sparse matrix implementation in Python. Score the majority rule and the two scikit-learn references using the same splits. Multinomial Naive Bayes uses alpha = 1. Logistic regression uses C = 1 and its default decision threshold.

![Validation F1 by k and representation](images/validation.svg)

**Selection uncertainty.** TF-IDF validation F1 was 0.8884 at k = 5 and 0.8878 at k = 1. The training folds favored k = 1 on average. The small validation gap is weak evidence for any single optimal k. The rule above selected k = 5 before test scoring.

| Configuration | Mean training-fold F1 | Sample SD |
|---|---:|---:|
| Word counts, k = 1 | 0.8312 | 0.0114 |
| TF-IDF, k = 5 | 0.8892 | 0.0072 |
| Multinomial Naive Bayes | 0.9228 | 0.0103 |
| Logistic regression | 0.9507 | 0.0079 |

See [fold scores](output/folds.csv), [cross-validation summary](output/cross_validation.csv) and [validation results](output/validation.csv).

## What the errors show

The tuned TF-IDF model was correct on 161 emails that the tuned word-count model missed. The reverse happened 92 times. The accuracy gap was **4.31 percentage points**. A paired 95% bootstrap interval was **2.38 to 6.25 points**. A two-sided exact McNemar test gave a Holm-adjusted p-value of 0.000034 across four comparisons. The [comparison table](output/comparisons.csv) reports unadjusted paired percentile intervals from 20,000 resamples and both raw and adjusted p-values. Deltas are model A minus model B, expressed as proportions.

TF-IDF missed 30 of 205 spam messages under 50 cleaned tokens (14.6%), compared with 55 of 552 longer messages (10.0%). The [error table](output/errors.csv) breaks down false-positive and false-negative rates using the actual class sizes in each group.

Exact duplicates are excluded. Related campaigns and templates may remain. In a sensitivity check, 103 test emails had a maximum training TF-IDF cosine similarity of at least 0.95. On the other 1,497 emails, TF-IDF scored 89.38% and word counts scored 84.57%. This cutoff describes the results and did not influence tuning. Statistical intervals assume independent messages. Related messages could make them too narrow. An external or time-based test would be needed before deployment.

## Implementation and verification

[Scala](src/main/scala/) implements counts, TF-IDF and k-NN directly. IDF is ln(N/df). Vectors are L2-normalized, so repeating each count by a common positive factor leaves cosine unchanged. The inverted index accumulates products across all shared terms, including equal-valued products. Only positive similarities vote. Equal scores follow seeded input order. Tied votes and empty neighborhoods use the training majority.

In Spark mode, Spark tokenizes documents and scores four partitions per prediction job. The driver collects the sample, fits the index and broadcasts it. Training must fit in driver memory and each worker must hold the index. Sequential mode shares the classifier. The [verification log](output/verification.json) covers 56,000 predictions across folds, validation and testing, including multiple k values per email. See [unit and consistency checks](output/checks.txt), [serialization check](output/serialization.txt) and [Spark execution status](output/spark_status.txt). Serialization alone does not verify Spark scheduling or cluster performance.

[Runtime and memory](output/performance.csv) are medians of [three fresh processes per model](output/performance_runs.csv). Model time starts from counted documents and includes model-specific feature construction, fitting or indexing, and prediction. Wall time also includes startup and loading. Peak resident memory includes the interpreter or JVM, data and model. Measurements describe these implementations on one Mac. The Scala models use a 3 GiB heap limit. Python math libraries use one thread. No cluster speedup is inferred.

## Reproduce the analysis

Use Python 3.13, a JDK 8 installation and sbt. The build pins Scala 2.11.8 and Spark 2.4.8 to match the original course environment. The profiling script uses macOS or Linux. Run from the extracted project root after following [data setup](data/README.md).

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
bash run.sh
```

The script rebuilds the sample, runs both test suites, computes the sequential results, checks every prediction in Python, measures resources and regenerates the tables and charts. Run `bash run.sh --spark` to include Spark. To check Spark separately on macOS, use `Verify-Spark.command`. It requires local sockets, checks four populated partitions per job and compares the complete Spark and sequential output files. Local Spark uses two worker threads on one computer. It cannot establish multi-machine performance.

Keep `data/spam_Emails_data.csv`, `work/`, `target/` and `.venv/` private. Only aggregate results and figures belong in the repository. The original submission used a different sample, code and scoring procedure. Historical slide and report values should remain separate from this experiment.
