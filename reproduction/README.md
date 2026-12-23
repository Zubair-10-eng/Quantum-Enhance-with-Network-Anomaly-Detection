# Satellite benchmark reproduction

This folder contains the runnable code for the reported CuCD-ID, ESA OPS-SAT-AD, and UNSW-IoTSAT experiments. The original notebooks remain at the repository root. The feature circuits use an exact CPU simulator. The PennyLane check compares the standalone simulator implementations with the circuit definitions in the original notebook.

## Environment

Use Python 3.14. The requirements pin the major scientific packages to the versions used for the reference run.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r reproduction/requirements.txt
.\.venv\Scripts\python.exe reproduction/run.py circuits
```

On Linux or macOS, use `.venv/bin/python` in place of the Windows executable. The reference runs were performed on Windows. CPU timing varies by machine.

## Dataset files

Download the CSVs from their publishers and put them together in a local directory. Dataset files and generated results are local inputs and outputs.

| Benchmark | Publisher | Required filenames |
| --- | --- | --- |
| CuCD-ID v3 | [Mendeley Data, version 3](https://doi.org/10.17632/7n2d42pm3n.3) | `consolidated_dataset_raw.csv`, `noised_dataset.csv` |
| ESA OPS-SAT-AD | [Zenodo release 15108715](https://doi.org/10.5281/zenodo.15108715) | `dataset.csv`, `segments.csv` |
| UNSW-IoTSAT | [Authors' repository and linked data folder](https://github.com/Osama-Abdelhameed/UNSW-IoTSAT) | `UNSW_IoTSAT.csv` |

The runner checks input checksums before training. The CuCD-ID check also verifies the temporal purge and the mapping between raw and augmented rows. Use a fresh output directory when inputs or experimental settings change.

## Run and verify

From the repository root, use the Python executable from the environment you just created.

```text
python reproduction/run.py all --data-dir /path/to/data --output-dir reproduction/artifacts
python reproduction/run.py verify --data-dir /path/to/data --output-dir reproduction/artifacts
```

`all` runs the three benchmarks in sequence and writes per-seed JSON, CuCD-ID split manifests and tuning records, comparison plots, and a Word report. Successful runs are checkpointed by experiment and seed. Exact UNSW transfer and RBF-SVM scoring can take considerable time.

The same runner accepts `cucd`, `esa`, and `unsw` to run benchmarks individually. After all three are complete, `report` regenerates the Word report from the existing metrics. `verify` checks the dataset fingerprints, split constraints, seed coverage, held-out class counts, and consistency between metrics and confusion matrices.

## Experiment coverage

- **CuCD-ID** uses shared, per-class chronological boundaries for the raw and augmented variants, with at least 20 seconds between partitions. It includes five-seed default and tuned comparisons, the kernel-alignment ablation, and the raw PCA Gaussian sweep. The augmented CSV supports aggregate evaluation.
- **ESA OPS-SAT-AD** uses the publisher's training and test flags and evaluates default and tuned comparisons across five seeds.
- **UNSW-IoTSAT** reproduces the completed cross-satellite experiments. The raw tree models use five seeds per direction, PCA and ZZ tree models use seed 0 per direction, and raw RBF-SVM uses seed 0 from Satellite 1 and seeds 0, 42, 123, and 2026 from Satellite 2. The later study's matched in-domain split is outside this run because its assignments are unavailable in the publisher CSV.
- SNT and CICIDS-2017 are covered by the original notebooks. The new runner covers the satellite experiments.
