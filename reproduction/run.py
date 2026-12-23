"""Commands for the completed satellite anomaly-detection experiments."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from paths import ROOT

INPUTS = {
    "cucd": {
        "consolidated_dataset_raw.csv": ("sha256", "2a6bb7bc9856099eef468dfe7df0043718a57c6ce84328e26b1883fa560c6ca2"),
        "noised_dataset.csv": ("sha256", "656fc2f23544469d8cbdca631747debc8dae7164621a2cd6740a5928cfae3c68"),
    },
    "esa": {
        "dataset.csv": ("md5", "5246fdc5e4630a4cecbf7fb6bc8b795e"),
        "segments.csv": ("md5", "72f109630abb933a386106897a631188"),
    },
    "unsw": {
        "UNSW_IoTSAT.csv": ("sha256", "06ef6681c90fbf4c43c0e8993cc2ccc803c21fa32ed30cbf54165b526c851521"),
    },
}
RUNS = {
    "cucd": (
        ("train_cucd.py", "raw", "default"),
        ("train_cucd.py", "augmented", "default"),
        ("train_cucd.py", "raw", "tuned"),
        ("train_cucd.py", "augmented", "tuned"),
        ("train_cucd_noise.py",),
        ("check_cucd.py",),
    ),
    "esa": (("train_esa.py",), ("tuned_alignment.py",)),
    "unsw": (
        ("train_unsw.py",),
        ("train_unsw_svm.py", "Satellite1"),
        ("train_unsw_svm.py", "Satellite2"),
    ),
}

def check_inputs(data, experiments):
    for experiment in experiments:
        for name, (algorithm, expected) in INPUTS[experiment].items():
            path = data / name
            if not path.is_file():
                raise SystemExit(f"Missing input: {path}. See reproduction/README.md for the dataset links.")
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, algorithm).hexdigest()
            if digest != expected:
                raise SystemExit(f"{algorithm.upper()} mismatch for {path}: expected {expected}, got {digest}.")
            print(f"Verified {name}.", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "cucd", "esa", "unsw", "verify", "report", "circuits"])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SATELLITE_DATA_DIR=str(data), SATELLITE_ARTIFACTS_DIR=str(output))

    def execute(*script_args):
        script, *flags = script_args
        subprocess.run([sys.executable, "-X", "utf8", "-u", str(ROOT / script), *flags], env=env, check=True)

    if args.stage == "circuits":
        execute("check_circuit.py")
        return
    if args.stage in ("all", "verify"):
        check_inputs(data, RUNS)
    elif args.stage in RUNS:
        check_inputs(data, (args.stage,))
    if args.stage in ("all", "esa", "verify"):
        execute("verify_results.py", "--esa-inputs")
    if args.stage == "all":
        for commands in RUNS.values():
            for command in commands:
                execute(*command)
        execute("verify_results.py")
        execute("report_cucd_clean.py")
    elif args.stage in RUNS:
        for command in RUNS[args.stage]:
            execute(*command)
    elif args.stage == "verify":
        execute("check_cucd.py")
        execute("verify_results.py")
    else:
        execute("verify_results.py")
        execute("report_cucd_clean.py")

if __name__ == "__main__":
    main()
