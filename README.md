# Satellite anomaly detection reproduction

This repository reproduces the reported classical and quantum feature-map experiments on **CuCD-ID v3**, **ESA OPS-SAT-AD**, and **UNSW-IoTSAT**. The runner trains the models, checks dataset and result integrity, and generates the comparison plots and Word report. The original SNT and CICIDS-2017 notebooks are also available in the repository.

**Reference revision** [5cfc7bd — satellite benchmark reproduction pipeline](https://github.com/Zubair-10-eng/Quantum-Enhance-with-Network-Anomaly-Detection/commit/5cfc7bd40139059387470d7a45cc54f306be5682)

[Download the supplementary methods and results (Word)](docs/Supplementary%20Methods%20and%20Results.docx)

## 1. Set up the environment

Use Python 3.14. Run these commands from the repository root. The reference experiments ran on Windows with CPU-based exact circuit simulation.

```powershell
git clone https://github.com/Zubair-10-eng/Quantum-Enhance-with-Network-Anomaly-Detection.git
cd Quantum-Enhance-with-Network-Anomaly-Detection
git checkout 5cfc7bd40139059387470d7a45cc54f306be5682
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r reproduction/requirements.txt
.\.venv\Scripts\python.exe reproduction/run.py circuits
```

On Linux or macOS, substitute `.venv/bin/python` for the Windows environment executable. The circuit check compares the fixed and trainable simulator outputs with the original PennyLane notebook on verification inputs.

## 2. Place the dataset CSVs in one directory

The examples below use `reproduction/data`. Keep the exact filenames. The runner verifies each input against its recorded checksum before training.

| Dataset | Required files | Source |
| --- | --- | --- |
| CuCD-ID v3 | `consolidated_dataset_raw.csv`, `noised_dataset.csv` | [Mendeley Data v3](https://doi.org/10.17632/7n2d42pm3n.3) |
| ESA OPS-SAT-AD | `dataset.csv`, `segments.csv` | [Zenodo record 15108715](https://doi.org/10.5281/zenodo.15108715) |
| UNSW-IoTSAT | `UNSW_IoTSAT.csv` | [Author repository and linked data folder](https://github.com/Osama-Abdelhameed/UNSW-IoTSAT) |

## 3. Run and verify the benchmark

```powershell
.\.venv\Scripts\python.exe reproduction/run.py all --data-dir reproduction/data --output-dir reproduction/artifacts
.\.venv\Scripts\python.exe reproduction/run.py verify --data-dir reproduction/data --output-dir reproduction/artifacts
```

`all` runs the three datasets and writes per-seed JSON, CuCD-ID split and tuning records, plots, and `Satellite anomaly detection results.docx`. UNSW-IoTSAT transfer and RBF-SVM scoring can take considerable CPU time. Repeat the same command and output path to resume from saved results. Choose a fresh output directory when changing inputs or experimental settings.

| Command | Purpose |
| --- | --- |
| `cucd`, `esa`, `unsw` | Run one dataset at a time. Use the same output directory to assemble the combined report. |
| `circuits` | Check exact simulator outputs against the notebook circuits. |
| `verify` | Check file fingerprints, dataset and split consistency, seed coverage, test class support, and metric arithmetic. |
| `report` | Regenerate plots and the Word report after completing all three dataset stages. |

## Reference comparisons

The CuCD-ID entries are the highest observed mean test macro-F1 within each representation family under the tuned protocol. Each mean uses the five seeds `0, 42, 123, 2026, 777`.

| CuCD-ID variant | Classical | Fixed ZZ | Trainable ZZ |
| --- | ---: | ---: | ---: |
| Raw | 1.0000 | 0.9998 | 0.9880 |
| Augmented | 0.9314 | 0.6228 | 0.8652 |

ESA OPS-SAT-AD uses the publisher's split of 1,594 training and 529 test segments. The leading tuned classical configuration achieved 0.9800 average precision and 0.9684 macro-F1. UNSW-IoTSAT covers transfer in both satellite directions. Raw tree models use five seeds per direction, and the PCA and ZZ comparisons use seed 0 per direction. The raw RBF-SVM seed coverage is documented in the reproduction guide. The matched UNSW in-domain evaluation remains pending because the study's split assignments are unavailable in the public CSV. [Detailed reproduction guide](https://github.com/Zubair-10-eng/Quantum-Enhance-with-Network-Anomaly-Detection/blob/5cfc7bd40139059387470d7a45cc54f306be5682/reproduction/README.md)
