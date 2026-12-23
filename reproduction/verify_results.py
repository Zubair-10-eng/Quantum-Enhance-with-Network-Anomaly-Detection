"""Validate the completed report's seed coverage, test support, and metric arithmetic."""
import json
import sys
from math import isclose
from statistics import mean

from paths import ARTIFACTS, DATA

SEEDS = (0, 42, 123, 2026, 777)
METRICS = ("accuracy", "precision", "recall", "macro_f1", "weighted_f1", "roc_auc", "ap")

def read(name):
    return json.loads((ARTIFACTS / name).read_text(encoding="utf8"))

def rows(name, count, seed, support):
    results = read(name)
    assert len(results) == count, name
    for result in results:
        assert result["seed"] == seed, name
        matrix = result["cm"]
        assert [sum(row) for row in matrix] == support, name
        diagonal = sum(row[i] for i, row in enumerate(matrix))
        assert isclose(diagonal / sum(support), result["accuracy"], abs_tol=1e-12), name
        assert isclose(mean(result["class_f1"]), result["macro_f1"], abs_tol=1e-12), name
        assert all(0 <= result[key] <= 1 for key in METRICS), name
        assert -1 <= result["mcc"] <= 1, name

def verify_esa_inputs():
    import pandas as pd

    keys = ["segment", "channel", "train", "anomaly"]
    features = pd.read_csv(DATA / "dataset.csv", usecols=keys)
    segments = pd.read_csv(DATA / "segments.csv", usecols=keys).drop_duplicates()
    pd.testing.assert_frame_equal(
        features[keys].sort_values("segment").reset_index(drop=True),
        segments[keys].sort_values("segment").reset_index(drop=True),
        check_dtype=False,
    )

def main():
    for variant, support in [("raw", [1000]*5), ("augmented", [447, 861, 884, 975, 989])]:
        for seed in SEEDS:
            rows(f"cucd_{variant}_default_{seed}.json", 33, seed, support)
            rows(f"cucd_{variant}_tuned_{seed}.json", 21, seed, support)
    for seed in SEEDS:
        rows(f"esa_results_{seed}.json", 54, seed, [416, 113])
    audit = read("unsw_audit.json")
    for source, target in [("Satellite1", "Satellite2"), ("Satellite2", "Satellite1")]:
        support = [audit["counts"][target][label] for label in audit["classes"]]
        for seed in SEEDS:
            rows(f"unsw_{source}_Raw_{seed}.json", 2, seed, support)
        rows(f"unsw_{source}_PCA_0.json", 6, 0, support)
        for seed in ((0,) if source == "Satellite1" else (0, 42, 123, 2026)):
            rows(f"unsw_{source}_RawSVM_{seed}.json", 1, seed, support)
    print("Verified seed coverage, held-out class support and metric arithmetic.")

if __name__ == "__main__":
    if sys.argv[1:] == ["--esa-inputs"]:
        verify_esa_inputs()
    else:
        main()
