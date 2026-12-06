# Replication package

Python code and inputs for reproducing the manuscript and appendix figures and tables. Methods and model specifications are described in the paper.

Run the commands in this README from the repository root, the directory containing `README.md` and `code/`.

## Package information

| Item | Information |
| --- | --- |
| Compilation date | 2026-11-01 |
| Author | Zhongrui Wu |
| Contact | herowzr@gmail.com |

## Reference environment and estimated runtime

The published bank forecasts were generated on native Ubuntu with NVIDIA RTX 4090 D and RTX 4080 SUPER GPUs. The workstation reference is for local testing and runtime estimates (Ubuntu under WSL on Windows). For bank retraining, use the hardware and software profiles in [Bank forecast replication](#bank-forecast-replication).

For planning, allow about **2 days** for a full bank-model training run. The reference estimate is **about 33 hours** when the models are trained sequentially. Actual time depends on the GPUs and the number of concurrent runs. The default forecast command loads saved weights, so its runtime depends on download speed and inference hardware.

Sentiment-classifier training and evaluation are estimated at approximately **1 day**, full-corpus sentiment inference and daily aggregation at **4–6 days**, and the complete sentiment workflow at approximately **7 days**.

## Package structure

| Path | Contents |
| --- | --- |
| `data/` | Direct plotting inputs, saved predictions and forum-coverage aggregates. |
| `data-raw/` | Bank daily series, CoVaR history, sentiment diagnostics and anonymous classification labels. |
| `Figure_*.py`, `Table_*.py` | Figure and table replication scripts. |
| `run_all_replications.py` | Entry point for all computational replications. |
| `code/` | Data preparation and model training code. |
| `plots/` | Generated figures. |
| `tables/` | Generated tables in CSV and Markdown. |
| `DATA_AVAILABILITY.md` | Source-data access, copyright and redistribution information. |

## Run all replications

```bash
python -m pip install -r requirements.txt
python run_all_replications.py
```

The entry point runs 16 steps using the supplied inputs and writes three figures and 20 table outputs. Model training is available through the scripts in `code/`.

The conceptual diagrams and configuration or definition tables are Fig. 1, Fig. 3, Tables 1–2, A1, A5 and A8.

## Bank forecast replication

| Command | Source of the predictions |
| --- | --- |
| `python code/train_informer.py` | Load the pretrained weights and saved test-entry random states, then predict. The script reuses verified cached files and downloads missing files. |
| `python code/train_informer.py --no_inference` | Use the archived one- and five-day forecast panels (28.49 MB total). This mode uses the Python standard library and requires no GPU. Bank or group filters select the corresponding per-pair forecasts. |
| `python code/train_informer.py --do_train` | Fit each model from the supplied inputs and paired seed, then generate new predictions. |

For training from scratch, use native Ubuntu and match the GPU and PyTorch/CUDA build for the original run. Use `--device cuda` to require GPU execution for training or inference.

| Bank training GPU | PyTorch | CUDA build |
| --- | --- | --- |
| RTX 4090 D | 2.13 | 13.0 |
| RTX 4090 D or RTX 4080 SUPER | 2.6 | 12.4 |

For the CUDA 12.4 environment, run `python -m pip install -r code/requirements-training.txt`. For the RTX 4090 D / CUDA 13.0 profile, use a separate Python 3.12 environment:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.13.0+cu130
python -m pip install "numpy==1.26.4" "pandas>=2.1,<2.3" "scipy>=1.11,<1.15" "scikit-learn>=1.3,<1.6" "matplotlib>=3.8,<3.10"
```

A complete run covers 14 banks, two horizons and 20 paired seeds per bank and horizon. Each pair contains one model with sentiment and one without. The 1,120 checkpoints total 192.19 GB (178.99 GiB). Use `--cache-dir PATH` to select a download cache. To run a single pair, use `python code/train_informer.py --bank-code 002142 --horizon 1 --group 5`. Bank or group filters write per-pair results and leave the full panels intact.

The 28 bank input files are in `data-raw/training_2012/`. Training and inference use `data-raw/training_2012/trading_calendar.csv` to align each forecast origin with its one- or five-trading-day target. Numerical predictions from fresh inference can vary across devices.

Anyone with the release link can download the bank models and forecasts without signing in. To use a local copy, pass the directory containing `models/`, `data/` and `Predictions/` with `--release-root PATH`. If a packaged bank input or trading calendar is missing, the runner can download it from the release's `data/` directory. The runner verifies the size and SHA-256 of inputs, weights and forecasts and reuses verified cached files on later runs. [Replication on Google Drive](https://drive.google.com/drive/folders/1Ypc2POI4Dzbr2WHnPHNdSYl-EVB-yRou)

### Forecast outputs and bank tables

By default, a full run writes `data/predictions_1day_20pairs.csv` and `data/predictions_5day_20pairs.csv`. Each panel has 116,480 rows, with an observed target and both forecasts at each of 416 dates per pair. Per-pair predictions are saved under `data/runs/<mode>/<bank>/h<horizon>/group_<NN>/predictions.csv`, where the mode is `inference`, `train` or `archive`.

The following commands read the two panels directly from `data/`:

```bash
python Table_03_CrossBank_Summary.py
python Table_04_Bank_Level_Forecast_Results.py
python Table_05_Primary_High_Risk_Evaluation.py
python Table_A6_A7_Bank_Level_Forecast_Losses.py
python Table_A9_A11_High_Risk_Robustness.py
```

These five scripts write eight tables to `tables/`. Tables 5 and A9–A11 also read the supplied `data-raw/All_CoVar_no_other_diff.csv` for the risk history and trading calendar. Table 6 and Tables A12–A13 use the separate aggregate-series inputs listed below.

To keep the supplied panels and tables, choose a separate output directory and pass that same prediction directory to any of the five bank table scripts. For example:

```bash
python code/train_informer.py --no_inference --output-dir results/bank
python Table_04_Bank_Level_Forecast_Results.py --data-dir results/bank --output-dir results/tables
```

### Original bank forecast inputs

For the manuscript values in Tables 3–5, A6–A7 and A9–A11, save the following two forecast panels in `results/original-bank/` using the filenames shown.

- [predictions_1day_20pairs.csv](https://raw.githubusercontent.com/herowzr2023/llm-systemic-risk-replication/d6a2fcf22f7d35af0786e8015ca06234fc2fd6c9/data/predictions_1day_20pairs.csv)
- [predictions_5day_20pairs.csv](https://raw.githubusercontent.com/herowzr2023/llm-systemic-risk-replication/d6a2fcf22f7d35af0786e8015ca06234fc2fd6c9/data/predictions_5day_20pairs.csv)

Pass `--data-dir results/original-bank --output-dir results/original-tables` to any of the five bank table scripts above. For Table 4, run the following command.

```bash
python Table_04_Bank_Level_Forecast_Results.py --data-dir results/original-bank --output-dir results/original-tables
```

## Figure environments

Use these environments to reproduce the figures pixel for pixel.

| Figures | Python | Matplotlib | Other packages |
| --- | --- | --- | --- |
| Figure 2 | 3.14.6 | 3.11.1 | NumPy 2.5.1, Pillow 12.3.0; Times New Roman font |
| Figures A1–A2 | 3.12.14 | 3.10.7 | NumPy 2.3.5, pandas 3.0.1 |

The root `requirements.txt` specifies the Figure 2 environment. Run Figure 2 in that environment.

```bash
python Figure_02_CrossBank_Diagnostics.py
```

Run Figures A1–A2 in a separate Python 3.12 environment.

```bash
python -m pip install matplotlib==3.10.7 numpy==2.3.5 pandas==3.0.1
python Figure_A1_Forecast_Paths.py
python Figure_A2_Forecast_Paths.py
```

Each figure accepts `--input` for its plotting CSV and `--output` for the PNG. Figure 2 uses the monthly cross-bank summary (`monthly_median_range.csv`). Figures A1 and A2 use their respective forecast-path files (`figure_A1_predictions.csv` and `figure_A2_predictions.csv`). For example:

```bash
python Figure_A1_Forecast_Paths.py --input data/figure_A1_predictions.csv --output results/plots/Figure_A1.png
```

The all-in-one entry point uses the same selected Python interpreter for every script. Use the corresponding figure environments above for pixel-identical rendering.

## Individual replications

Run an individual script with `python <script>`. Shared input names below refer to files in `data/` unless a different directory is shown.

| Figure or table | Script | Input |
| --- | --- | --- |
| Figure 2 | `Figure_02_CrossBank_Diagnostics.py` | `monthly_median_range.csv` |
| Figures A1–A2 | `Figure_A1_Forecast_Paths.py`, `Figure_A2_Forecast_Paths.py` | `figure_A1_predictions.csv`, `figure_A2_predictions.csv` |
| Table 3 | `Table_03_CrossBank_Summary.py` | `predictions_1day_20pairs.csv`, `predictions_5day_20pairs.csv` |
| Table 4 | `Table_04_Bank_Level_Forecast_Results.py` | Same paired prediction files |
| Table 5 | `Table_05_Primary_High_Risk_Evaluation.py` | Paired predictions and `data-raw/All_CoVar_no_other_diff.csv` |
| Table 6 | `Table_06_Secondary_Aggregate_Losses.py` | `aggregate_predictions_h1_20groups.csv`, `aggregate_predictions_h5_20groups.csv` |
| Table A2 | `Table_A2_Sentiment_Classification.py` | `sentiment_classification_predictions.csv` |
| Table A2-1 | `Table_A2_1_Class_Distribution.py` | `data-raw/sentiment_classification/sentiment_labels.csv` and `split_ids.json` |
| Table A2-2 | `Table_A2_2_Heldout_Confidence_Intervals.py` | `sentiment_classification_predictions.csv` |
| Tables A3–A4 | `Table_A3_Sentiment_Descriptive_Statistics.py`, `Table_A4_Lagged_Sentiment_Risk_Correlations.py` | ICBC series in `data-raw/full_period/with_sentiment/` and sector series in `data-raw/sentiment_diagnostics/` |
| Tables A6–A7 | `Table_A6_A7_Bank_Level_Forecast_Losses.py` | Paired prediction files |
| Tables A9–A11 | `Table_A9_A11_High_Risk_Robustness.py` | Paired predictions and CoVaR history |
| Tables A12–A13 | `Table_A12_A13_Secondary_Aggregate_Results.py` | Aggregate prediction files |
| Table A14 | `Table_A14_Forum_Coverage.py` | Four aggregate inputs in `data/forum_coverage/` |

## Sentiment classification and forum coverage

Use the archived model outputs to reproduce the classification tables.

```bash
python code/train_sentiment_model.py --no_inference
python Table_A2_Sentiment_Classification.py
python Table_A2_1_Class_Distribution.py
python Table_A2_2_Heldout_Confidence_Intervals.py
```

The first command downloads the anonymous predictions for all 12 classifiers and joins them to the published labels and fixed split. It writes the 96,000 training and held-out predictions to `data/sentiment_classification_predictions.csv` and the 24,000 validation predictions to `data/predictions_validation.csv`. Tables A2 and A2-2 use the first file. Table A2-1 uses the labels and split alone. Table outputs are written to `tables/`.

The archive command uses standard-library Python without either GPU environment. Table A2-2 also requires NumPy for the bootstrap.

### Run fresh predictions

For the closest reproduction, use native Ubuntu and match the reference GPU, software versions and device placement. The fine-tuned Llama classifier was originally evaluated on an RTX 4080 SUPER with CPU offload. The reference runs used Ubuntu 22.04.5 LTS for this setup and for GPU-only inference of four fitted BERT classifiers on RTX 4080 SUPER and six untuned Llama baselines on RTX 4090 D. The GPU-only reference run for Chinese-ROBERTa-wwm-ext used Ubuntu 24.04.2 LTS and an RTX 4090 D.

For a full 12-model run on one GPU at the original batch sizes, we recommend a CUDA GPU with native BF16 support and about 24 GB of GPU memory. Reserve host RAM for LoRA CPU offload. Create the two inference environments below, then run the CLI once. Each classifier runs in a separate process, saves its predictions and releases its CUDA memory before the next model starts.

| Model group | Python | NumPy | PyTorch CUDA build | Transformers | Requirements |
|---|---|---|---|---|---|
| LoRA emotion classifier and five fitted BERT classifiers | 3.10.19 | 1.26.4 | `2.6.0+cu124` | `4.57.1` | [Fitted models](code/requirements-sentiment.txt) |
| Six untuned Llama baselines | 3.12.13 | 2.5.1 | `2.13.0+cu130` | `4.57.6` | [Untuned baselines](code/requirements-sentiment-baselines.txt) |

This PowerShell example assumes the Windows Python launcher selects the patch versions in the table. When several patch versions are installed, use the full paths to the corresponding Python executables.

```powershell
py -3.10 -m venv .venv-sentiment-fitted
.\.venv-sentiment-fitted\Scripts\python.exe -m pip install -r code/requirements-sentiment.txt
py -3.12 -m venv .venv-sentiment-baselines
.\.venv-sentiment-baselines\Scripts\python.exe -m pip install -r code/requirements-sentiment-baselines.txt
```

On Ubuntu, use the corresponding Python versions and each environment's `bin/python`. For environments stored elsewhere, set `IJF_SENTIMENT_FITTED_PYTHON` and `IJF_SENTIMENT_BASELINES_PYTHON` to the paths of the corresponding Python executables.

Use Hugging Face Hub `0.36.2` and the PyTorch CUDA build specified for each group. [CUDA 12.4 wheels](https://download.pytorch.org/whl/cu124/torch/) · [CUDA 13.0 wheels](https://download.pytorch.org/whl/cu130/torch/)

Use PEFT `0.17.1` for LoRA inference. For LoRA training, use PyTorch `2.13.0+cu130`, Transformers `4.57.6` and PEFT `0.18.1` on Ubuntu.

**Llama-3-Chinese-8B-Instruct-v3-emotion — Built with Meta Llama 3.** The released adapter uses the pinned `hfl/llama-3-chinese-8b-instruct-v3` base. The release includes licenses, notices and model-file checksums. [Sentiment Models on Google Drive](https://drive.google.com/drive/folders/1IjWNbsqZTWn7HxGOBQ8Ud0uAJQOoQlC6) · [Release manifest](https://drive.google.com/file/d/1pTfvoMQbp0hCI_zfo2j_ypH3CGb_iIRK/view)

Two untuned baselines require Meta's approval for the first download. Sign in to Hugging Face and check access on both model pages. Where prompted, accept the license and submit the request. Once approved, run `hf auth login` on the inference machine and enter a Hugging Face read token from the approved account. The review token for the labeled sample is entered separately. [Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) · [Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) · [Access instructions](https://huggingface.co/docs/hub/models-gated#access-gated-models-as-a-user)

If Hugging Face denies access to either model and its weights are unavailable locally, inference continues with the other classifiers. Predictions for the skipped model are blank, and Tables A2 and A2-2 show `NA` for its scores. Zero is a valid neutral sentiment prediction. Table A2-1 uses the reference labels and split alone. To reproduce all twelve archived classifiers' results, run `python code/train_sentiment_model.py --no_inference`. This mode requires no Hugging Face access.

```bash
python code/train_sentiment_model.py --output-dir outputs/sentiment
```

Enter a valid review token at the hidden prompt or use `IJF_REVIEW_TOKEN` in a noninteractive run. For a 30-day credential issued through the Google-hosted review service, run `python code/train_sentiment_model.py --dry-run` and enter the credential to verify access and sample counts before loading any models. During inference the script reads downloaded titles into memory and passes them to each model process through a private pipe. Authorized reviewers with a local copy can supply `--labels PATH` for a CSV with `bank,title,final_label` in public-label order. Keep this input outside the repository. A blank, invalid or expired review token selects the public archive, even with `--task-id`. This fallback and `--no_inference` run in standard-library Python.

By default, the fine-tuned LoRA classifier uses a 14 GiB GPU memory budget and places the remaining layers in host RAM (`--cpu-offload`). Use `--full-gpu` to place the classifier and its adapter entirely on CUDA. The five fitted BERT classifiers and six untuned Llama baselines run entirely on the GPU.

After all 12 classifiers finish, the CLI validates the fixed sample IDs, labels and splits and writes `sentiment_classification_predictions.csv` (96,000 training and held-out predictions), `predictions_validation.csv` (24,000 validation predictions), and `sentiment_classification_predictions_wide.csv` (10,000 anonymous IDs with one prediction column per model). The run's per-model files are under `sentiment_inference_runs/` in the output directory. Use the Table A2 model names with `--task-id` to select classifiers. A partial inference run writes `sentiment_inference_sample.csv`.

For fresh results, point Tables A2 and A2-2 to the output directory. Run A2-2 in an environment with NumPy.

```bash
python Table_A2_Sentiment_Classification.py --data-dir outputs/sentiment --output-dir outputs/sentiment/tables
python Table_A2_2_Heldout_Confidence_Intervals.py --data-dir outputs/sentiment --output-dir outputs/sentiment/tables
```

To fit the models again, use `--do_train --labels PATH` with persistent authorized input and a private training directory.

To reproduce forum coverage from the public aggregates, run:

```bash
python code/prepare_forum_coverage_data.py
python Table_A14_Forum_Coverage.py
```

The first command validates the four aggregate inputs in `data/forum_coverage/`. Researchers with authorized access to the 15 source files can rebuild these inputs with `--source-dir PATH`. Table A14 describes the full forum collection. The 10,000 classification examples serve a separate purpose.

## Code

`code/` contains scripts for data preparation, bank forecasting, sentiment classification, and language model fine-tuning and inference. For the secondary aggregate forecasts in Section 4.5, use the saved predictions and the table scripts listed above. [Availability of aggregate training inputs](DATA_AVAILABILITY.md#aggregate-forecasts)

The bank-model seeds are recorded in `code/training_seeds.csv`. Each bank-level experiment uses the same seed for the models with and without sentiment.

## Informer citation

The implementation in `code/informer/` is adapted from [zhouhaoyi/Informer2020](https://github.com/zhouhaoyi/Informer2020). The upstream Apache-2.0 license and attribution are retained in `code/informer/LICENSE` and `code/informer/NOTICE`.

Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., & Zhang, W. (2021). Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting. *Proceedings of the AAAI Conference on Artificial Intelligence, 35*(12), 11106–11115. [doi:10.1609/aaai.v35i12.17325](https://doi.org/10.1609/aaai.v35i12.17325).
