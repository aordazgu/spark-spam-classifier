# Dataset setup

The source is the [190K+ Spam/Ham Email Dataset for Classification](https://www.kaggle.com/datasets/meruvulikith/190k-spam-ham-email-dataset-for-classification).

Download the dataset from Kaggle and extract `spam_Emails_data.csv` (357,681,979 bytes). Save it at `data/spam_Emails_data.csv` in the repository before running the project. The raw emails and generated sample stay on your computer.

The file must contain 193,852 records with columns `label,text`. The sampler checks SHA-256 `e7f57b47676e456ebf9866dc1fd311a93e923458c76a22b6ea5c9439f4da58aa`. Keep the original encoding and line endings. Opening and saving this file in a spreadsheet may change its bytes.

Do not publish the CSV or the generated sample.
