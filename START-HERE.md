# CSC 369 final project

The [report](reports/CSC369-Spam-Classification-Report.pdf) and [slides](presentation/CSC369-Spam-Classification-Slides.pdf) cover the same experiment. You can edit the [Word report](reports/CSC369-Spam-Classification-Report.docx) and [PowerPoint presentation](presentation/CSC369-Spam-Classification-Slides.pptx).

The [test results](output/test.csv) cover 1,600 held-out emails. With k chosen on the validation set, BoW reached 85.50% accuracy and TF-IDF reached 89.81%. Logistic regression reached 95.94%.

The [Spark verification](output/spark_status.txt) confirms that Spark and sequential Scala agreed on all 56,000 predictions and both choices of k. These include multiple predictions per email.

## Running the project

Read the [setup instructions](README.md#reproduce-the-analysis) for the dependencies and commands. On a Mac with the required software, double-click `Verify-Spark.command` to repeat the Spark comparison. To reproduce the full analysis with Spark, run `bash run.sh --spark`.

Keep the original email data and the contents of `work/` private. The [data instructions](data/README.md) explain where the input belongs.
