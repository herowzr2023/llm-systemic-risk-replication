# Data availability

## Bank forecast replication

The 28 bank inputs and the 2,688-date trading calendar are in `data-raw/training_2012/`. Pretrained checkpoints, forecast panels, per-pair forecasts and saved test-entry random states are available on [Google Drive](https://drive.google.com/drive/folders/1Ypc2POI4Dzbr2WHnPHNdSYl-EVB-yRou). [Bank replication commands](README.md#bank-forecast-replication)

The complete post-level forum archive is not redistributed with this replication package because of third-party copyright and redistribution-rights considerations. The source is [Eastmoney Guba](https://guba.eastmoney.com/); source content is subject to the rights of its respective owners and the platform's [terms of service](https://about.eastmoney.com/home/protocol).

## Sentiment classification

The public sentiment-classification inputs contain 10,000 final labels in `data-raw/sentiment_classification/sentiment_labels.csv` (`sample_id,final_label`), the ordered 7,000/2,000/1,000 split in `split_ids.json`, and 96,000 saved train/test predictions in `data/sentiment_classification_predictions.csv` (`model,split,sample_id,true_label,predicted_label`). Anonymous sample IDs link these files. The package contains no bank-title text, raw model-generated text, source-post identifiers or mapping to forum records.

The released full prediction file contains one row per anonymous sample ID and one column of predicted labels per classifier (−1, 0 or 1). It covers all 12 classifiers and all 10,000 samples, including the 2,000 validation samples. Titles, bank names, source-post identifiers and reference labels are excluded from this file. The public reference labels and split allow readers to reproduce Tables A2, A2-1 and A2-2 without access to the text. [Replication commands](README.md#sentiment-classification-and-forum-coverage)

The separate review input contains only the bank name, post title and final reference label. Its row order matches the public label file. Authorized reviewers can request a 30-day download credential from the corresponding author. Enter it at the script's hidden prompt. The public model and prediction release contains no review credential or source titles. The review sample covers 10,000 pre-2012 observations. The complete source archive used for forum coverage remains restricted.

## Aggregate forecasts

Use `data/aggregate_predictions_h1_20groups.csv` and `data/aggregate_predictions_h5_20groups.csv` for Tables 6, A12 and A13. Use `data/figure_A1_predictions.csv` and `data/figure_A2_predictions.csv` for Figures A1 and A2, respectively. Replication starts from the saved forecasts. The daily inputs and matching code for retraining the aggregate models are unavailable in this release.

## Forum coverage

The public inputs in `data/forum_coverage/` contain bank-by-subperiod post counts, active-day counts, distinct-author-label counts, calendar-period metadata, archive inventory totals and separate marginal frequency distributions for views and comments. They contain no post identifiers, individual publication dates, author labels, titles, text or URLs. View and comment distributions are not linked at the post level.

`Table_A14_Forum_Coverage.py` reproduces all four Table A14 panels from these aggregate inputs. It calculates calendar exposure, zero-post days and active-day percentages, and reconstructs record-level linear quantiles from the marginal frequencies. Post, active-day and distinct-author-label counts are provided as aggregate statistics. `code/prepare_forum_coverage_data.py` generates the aggregate inputs for researchers with access to the retained source records.

Researchers seeking source forum records should consult the source platform and obtain any required access and reuse permissions. Any provision of post-level records for independent verification is subject to the applicable rights and permissions. This package does not grant redistribution rights to source forum content.
