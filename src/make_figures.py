import csv

import numpy as np

from data import read_split
from evaluate import (
    MODEL_NAMES,
    error_analysis,
    plot_confusion_matrices,
    plot_model_comparison,
    plot_roc_curves,
    plot_training_curves,
)
from utils import ensure_dirs, load_config, load_json, resolve_path, save_json


def read_predictions(path):
    rows = {}
    with open(resolve_path(path), "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows[int(row["row_id"])] = (int(row["label"]), float(row["prob"]))
    ordered = [rows[index] for index in range(len(rows))]
    labels = np.asarray([item[0] for item in ordered])
    probabilities = np.asarray([item[1] for item in ordered])
    return labels, probabilities


def load_validation_metric(config, name):
    candidates = [f"{config['paths']['metrics']}/{name}_val.json"]
    if name == "baseline_lr":
        candidates.append(f"{config['paths']['metrics']}/baseline_val.json")
    for candidate in candidates:
        try:
            data = load_json(candidate)
            values = data.get("best_val_metrics", data)
            if "macro_f1" in values:
                return values
        except FileNotFoundError:
            continue
    return {}


def main():
    config = load_config()
    ensure_dirs(config)
    test_rows = read_split(config["paths"]["data_processed"] + "/test.csv")
    labels = np.asarray([row["label"] for row in test_rows])

    metrics = {}
    probabilities_by_model = {}
    for name in MODEL_NAMES:
        metrics[name] = load_json(f"{config['paths']['metrics']}/{name}_test.json")
        pred_labels, probabilities = read_predictions(f"{config['paths']['metrics']}/predictions_{name}.csv")
        if not np.array_equal(pred_labels.astype(int), labels):
            raise RuntimeError(f"Label mismatch for {name}")
        probabilities_by_model[name] = probabilities

    plot_model_comparison(metrics, config["paths"]["figures"] + "/model_comparison.png")
    plot_confusion_matrices(metrics, config["paths"]["figures"] + "/confusion_matrices.png")
    plot_roc_curves(labels, probabilities_by_model, config["paths"]["figures"] + "/roc_curves.png")
    plot_training_curves(config, config["paths"]["figures"] + "/training_curves.png")

    error_summaries = {}
    for name in MODEL_NAMES:
        error_summaries[name] = error_analysis(
            test_rows,
            labels,
            probabilities_by_model[name],
            name,
            config["paths"]["metrics"] + f"/error_cases_{name}.csv",
        )
    best_model = max(MODEL_NAMES, key=lambda name: metrics[name]["macro_f1"])
    error_report = {
        "best_model": best_model,
        "models": error_summaries,
        "top_error_cases": error_summaries[best_model]["top_cases"],
    }
    save_json(error_report, config["paths"]["metrics"] + "/error_analysis.json")

    comparison = []
    for name in MODEL_NAMES:
        validation = load_validation_metric(config, name)
        comparison.append(
            {
                "model": name,
                "accuracy": metrics[name]["accuracy"],
                "macro_f1": metrics[name]["macro_f1"],
                "precision_macro": metrics[name]["precision_macro"],
                "recall_macro": metrics[name]["recall_macro"],
                "roc_auc": metrics[name]["roc_auc"],
                "val_macro_f1": validation.get("macro_f1"),
            }
        )
    save_json({"best_model": best_model, "models": comparison}, config["paths"]["metrics"] + "/model_comparison.json")
    with open(resolve_path(config["paths"]["metrics"] + "/model_comparison.csv"), "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison[0].keys()))
        writer.writeheader()
        writer.writerows(comparison)


if __name__ == "__main__":
    main()
