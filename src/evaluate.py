import csv
import json
import logging
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.nn import BCEWithLogitsLoss
from torch.utils.data import DataLoader

from data import TextClassificationDataset, load_vocab, read_split
from models import build_model
from utils import ensure_dirs, get_device, load_config, load_json, resolve_path, save_json, seed_everything

MODEL_NAMES = ["baseline_lr", "textcnn", "bilstm"]
PLOT_NAMES = {"baseline_lr": "TF-IDF + LR", "textcnn": "TextCNN", "bilstm": "BiLSTM"}
COLORS = {"baseline_lr": "#F58518", "textcnn": "#4C78A8", "bilstm": "#54A24B"}


def setup_logging(log_path):
    log_path = resolve_path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def compute_metrics(labels, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    report = classification_report(labels, predictions, digits=4, zero_division=0, output_dict=True)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "precision_macro": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": [[int(value) for value in row] for row in matrix],
        "classification_report": report,
        "positive_rate_pred": float(predictions.mean()),
    }


def predict_deep(model, loader, device):
    model.eval()
    labels_all = []
    probs_all = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"]
            logits = model(input_ids)
            probs = torch.sigmoid(logits).cpu().numpy()
            labels_all.append(labels.numpy())
            probs_all.append(probs)
    return np.concatenate(labels_all), np.concatenate(probs_all)


def save_predictions(name, labels, probabilities, path):
    predictions = (probabilities >= 0.5).astype(int)
    with open(resolve_path(path), "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["row_id", "label", "pred", "prob"])
        writer.writeheader()
        for index, (label, pred, prob) in enumerate(zip(labels, predictions, probabilities)):
            writer.writerow(
                {
                    "row_id": index,
                    "label": int(label),
                    "pred": int(pred),
                    "prob": f"{float(prob):.6f}",
                }
            )


def plot_model_comparison(metrics, output_path):
    names = list(metrics.keys())
    metric_keys = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("roc_auc", "ROC-AUC")]
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for index, (key, label) in enumerate(metric_keys):
        values = [metrics[name][key] for name in names]
        bars = ax.bar(x + (index - 1) * width, values, width, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.002, f"{value:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([PLOT_NAMES[name] for name in names])
    ax.set_ylim(0.80, 1.0)
    ax.set_ylabel("Test Score")
    ax.set_title("Model Comparison on Test Set")
    ax.legend(loc="upper left", ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(resolve_path(output_path), dpi=160)
    plt.close(fig)


def plot_confusion_matrices(metrics, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, name in zip(axes, MODEL_NAMES):
        matrix = np.asarray(metrics[name]["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues")
        ax.set_title(PLOT_NAMES[name])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Negative", "Positive"])
        ax.set_yticklabels(["Negative", "Positive"])
        threshold = matrix.max() / 2
        for row in range(2):
            for col in range(2):
                value = matrix[row, col]
                color = "white" if value > threshold else "#111111"
                ax.text(col, row, str(value), ha="center", va="center", fontsize=12, color=color)
    fig.tight_layout()
    fig.savefig(resolve_path(output_path), dpi=160)
    plt.close(fig)


def plot_roc_curves(labels, probabilities_by_model, output_path):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name in MODEL_NAMES:
        probabilities = probabilities_by_model[name]
        fpr, tpr, _ = roc_curve(labels, probabilities)
        auc_value = roc_auc_score(labels, probabilities)
        ax.plot(fpr, tpr, label=f"{PLOT_NAMES[name]} (AUC={auc_value:.4f})", color=COLORS[name], linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on Test Set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(resolve_path(output_path), dpi=160)
    plt.close(fig)


def plot_training_curves(config, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in ("textcnn", "bilstm"):
        path = f"{config['paths']['logs']}/{name}_history.json"
        try:
            summary = load_json(path)
        except FileNotFoundError:
            continue
        history = summary["history"]
        epochs = [item["epoch"] for item in history]
        axes[0].plot(epochs, [item["train_loss"] for item in history], marker="o", label=f"{PLOT_NAMES[name]} train")
        axes[0].plot(epochs, [item["val_loss"] for item in history], marker="o", linestyle="--", label=f"{PLOT_NAMES[name]} val")
        axes[1].plot(epochs, [item["val_macro_f1"] for item in history], marker="o", label=f"{PLOT_NAMES[name]} val Macro-F1")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Macro-F1")
    axes[1].set_title("Validation Macro-F1")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(resolve_path(output_path), dpi=160)
    plt.close(fig)


def error_analysis(test_rows, labels, probabilities, name, output_csv):
    predictions = (probabilities >= 0.5).astype(int)
    wrong = predictions != labels
    confidence = np.where(predictions == 1, probabilities, 1 - probabilities)
    false_positives = int(((predictions == 1) & (labels == 0)).sum())
    false_negatives = int(((predictions == 0) & (labels == 1)).sum())
    wrong_indices = np.where(wrong)[0]
    ordered = sorted(wrong_indices, key=lambda index: confidence[index], reverse=True)
    lengths = np.asarray([len(row["tokens"].split()) for row in test_rows])
    negation_tokens = {"no", "not", "nor", "never", "none", "nobody", "nothing", "neither", "nowhere", "cannot", "can't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't", "won't", "wouldn't", "shouldn't", "couldn't"}
    negation_flags = np.asarray(
        [any(token in negation_tokens for token in row["tokens"].split()) for row in test_rows],
        dtype=bool,
    )
    negation_count = int(negation_flags.sum())
    non_negation_count = int(len(negation_flags) - negation_count)
    wrong_with_negation = int((wrong & negation_flags).sum())
    wrong_without_negation = int((wrong & ~negation_flags).sum())
    cases = []
    with open(resolve_path(output_csv), "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["row_id", "label", "pred", "prob", "confidence", "token_length", "has_negation", "tokens", "text"],
        )
        writer.writeheader()
        for index in ordered[:20]:
            row = test_rows[index]
            has_negation = any(token in negation_tokens for token in row["tokens"].split())
            writer.writerow(
                {
                    "row_id": int(index),
                    "label": int(labels[index]),
                    "pred": int(predictions[index]),
                    "prob": f"{float(probabilities[index]):.6f}",
                    "confidence": f"{float(confidence[index]):.6f}",
                    "token_length": int(lengths[index]),
                    "has_negation": str(has_negation),
                    "tokens": row["tokens"],
                    "text": row["text"],
                }
            )
            if len(cases) < 10:
                snippet = " ".join(row["text"].split())
                if len(snippet) > 360:
                    snippet = snippet[:360] + "..."
                cases.append(
                    {
                        "row_id": int(index),
                        "label": int(labels[index]),
                        "pred": int(predictions[index]),
                        "prob": round(float(probabilities[index]), 4),
                        "confidence": round(float(confidence[index]), 4),
                        "token_length": int(lengths[index]),
                        "has_negation": bool(has_negation),
                        "text": snippet,
                    }
                )
    summary = {
        "model": name,
        "total_errors": int(wrong.sum()),
        "error_rate": round(float(wrong.mean()), 4),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "high_confidence_errors": int((confidence[wrong] >= 0.9).sum()),
        "mean_token_length_correct": round(float(lengths[~wrong].mean()), 2),
        "mean_token_length_wrong": round(float(lengths[wrong].mean()), 2),
        "negation_reviews": negation_count,
        "error_rate_with_negation": round(float(wrong_with_negation / max(negation_count, 1)), 4),
        "error_rate_without_negation": round(float(wrong_without_negation / max(non_negation_count, 1)), 4),
        "errors_with_negation_fraction": round(float(wrong_with_negation / max(int(wrong.sum()), 1)), 4),
        "top_cases": cases,
    }
    return summary


def main():
    config = load_config()
    ensure_dirs(config)
    seed_everything(config["seed"])
    setup_logging(config["paths"]["logs"] + "/evaluate.log")
    start = time.perf_counter()

    test_rows = read_split(config["paths"]["data_processed"] + "/test.csv")
    labels = np.asarray([row["label"] for row in test_rows])
    test_texts = [row["tokens"] for row in test_rows]
    metrics = {}
    probabilities_by_model = {}
    predictions_paths = {}

    vectorizer = joblib.load(resolve_path(config["paths"]["checkpoints"] + "/tfidf_vectorizer.joblib"))
    baseline = joblib.load(resolve_path(config["paths"]["checkpoints"] + "/baseline_lr.joblib"))
    baseline_probs = baseline.predict_proba(vectorizer.transform(test_texts))[:, 1]
    probabilities_by_model["baseline_lr"] = baseline_probs
    metrics["baseline_lr"] = compute_metrics(labels, baseline_probs)
    predictions_paths["baseline_lr"] = config["paths"]["metrics"] + "/predictions_baseline_lr.csv"
    save_predictions("baseline_lr", labels, baseline_probs, predictions_paths["baseline_lr"])
    logging.info("Test baseline_lr: %s", {key: round(metrics["baseline_lr"][key], 4) for key in ("accuracy", "macro_f1", "roc_auc")})

    vocab = load_vocab(config["paths"]["checkpoints"] + "/vocab.json")
    device = get_device()
    criterion = BCEWithLogitsLoss()
    for model_name in ("textcnn", "bilstm"):
        checkpoint = torch.load(resolve_path(config["paths"]["checkpoints"] + f"/{model_name}.pt"), map_location=device, weights_only=False)
        model_config = checkpoint["model_config"]
        deep_config = checkpoint["deep_config"]
        build_config = {"deep": {"embedding_dim": deep_config["embedding_dim"], model_name: model_config}}
        model = build_model(model_name, checkpoint["vocab_size"], build_config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        dataset = TextClassificationDataset(test_rows, vocab, checkpoint["max_len"])
        loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
        model_labels, probabilities = predict_deep(model, loader, device)
        if not np.array_equal(model_labels.astype(int), labels):
            raise RuntimeError(f"Label order mismatch for {model_name}")
        probabilities_by_model[model_name] = probabilities
        metrics[model_name] = compute_metrics(labels, probabilities)
        predictions_paths[model_name] = config["paths"]["metrics"] + f"/predictions_{model_name}.csv"
        save_predictions(model_name, labels, probabilities, predictions_paths[model_name])
        logging.info("Test %s: %s", model_name, {key: round(metrics[model_name][key], 4) for key in ("accuracy", "macro_f1", "roc_auc")})

    for name in MODEL_NAMES:
        save_json(metrics[name], config["paths"]["metrics"] + f"/{name}_test.json")

    comparison = []
    val_metrics = {}
    for name in MODEL_NAMES:
        val_candidates = [f"{config['paths']['metrics']}/{name}_val.json"]
        if name == "baseline_lr":
            val_candidates.append(f"{config['paths']['metrics']}/baseline_val.json")
        val_metrics[name] = {}
        for val_path in val_candidates:
            try:
                val_data = load_json(val_path)
                val_metrics[name] = val_data.get("best_val_metrics", val_data)
                break
            except FileNotFoundError:
                continue
        row = {"model": name}
        row.update({key: metrics[name][key] for key in ("accuracy", "macro_f1", "precision_macro", "recall_macro", "roc_auc")})
        row["val_macro_f1"] = val_metrics[name].get("macro_f1")
        comparison.append(row)
    best_model = max(MODEL_NAMES, key=lambda name: metrics[name]["macro_f1"])
    save_json({"best_model": best_model, "models": comparison}, config["paths"]["metrics"] + "/model_comparison.json")
    with open(resolve_path(config["paths"]["metrics"] + "/model_comparison.csv"), "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison[0].keys()))
        writer.writeheader()
        writer.writerows(comparison)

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
    best_name = best_model
    error_report = {
        "best_model": best_name,
        "models": error_summaries,
        "top_error_cases": error_summaries[best_name]["top_cases"],
    }
    save_json(error_report, config["paths"]["metrics"] + "/error_analysis.json")
    logging.info("Best model on test set: %s (macro_f1=%.4f)", best_name, metrics[best_name]["macro_f1"])
    logging.info("Evaluation finished in %.1fs", time.perf_counter() - start)


if __name__ == "__main__":
    main()
