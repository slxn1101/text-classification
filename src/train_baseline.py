import argparse
import logging
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from data import read_split
from utils import ensure_dirs, load_config, resolve_path, save_json, seed_everything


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


def evaluate_predictions(labels, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "precision_macro": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_dirs(config)
    seed_everything(config["seed"])
    setup_logging(config["paths"]["logs"] + "/baseline_train.log")

    processed_dir = config["paths"]["data_processed"]
    train_rows = read_split(processed_dir + "/train.csv")
    val_rows = read_split(processed_dir + "/val.csv")
    x_train = [row["tokens"] for row in train_rows]
    y_train = np.asarray([row["label"] for row in train_rows])
    x_val = [row["tokens"] for row in val_rows]
    y_val = np.asarray([row["label"] for row in val_rows])

    baseline_config = config["baseline"]
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(baseline_config["ngram_range"]),
        max_features=baseline_config["max_features"],
        min_df=baseline_config["min_df"],
        sublinear_tf=baseline_config["sublinear_tf"],
        dtype=np.float32,
    )
    vectorizer_start = time.perf_counter()
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_val_tfidf = vectorizer.transform(x_val)
    vectorizer_seconds = time.perf_counter() - vectorizer_start
    logging.info(
        "TF-IDF fitted on training data: shape=%s, vocab=%d, time=%.2fs",
        x_train_tfidf.shape,
        len(vectorizer.vocabulary_),
        vectorizer_seconds,
    )

    trials = []
    for c_value in baseline_config["C_values"]:
        start = time.perf_counter()
        model = LogisticRegression(
            C=c_value,
            max_iter=baseline_config["max_iter"],
            solver="liblinear",
            random_state=config["seed"],
        )
        model.fit(x_train_tfidf, y_train)
        probabilities = model.predict_proba(x_val_tfidf)[:, 1]
        metrics = evaluate_predictions(y_val, probabilities)
        metrics["train_accuracy"] = float(accuracy_score(y_train, model.predict(x_train_tfidf)))
        metrics["C"] = float(c_value)
        metrics["fit_seconds"] = round(time.perf_counter() - start, 3)
        trials.append(metrics)
        logging.info(
            "C=%.2f | val_acc=%.4f | val_macro_f1=%.4f | val_auc=%.4f | %.2fs",
            c_value,
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["roc_auc"],
            metrics["fit_seconds"],
        )

    best = sorted(trials, key=lambda item: (item["macro_f1"], item["roc_auc"]), reverse=True)[0]
    best_model = LogisticRegression(
        C=best["C"],
        max_iter=baseline_config["max_iter"],
        solver="liblinear",
        random_state=config["seed"],
    )
    best_model.fit(x_train_tfidf, y_train)

    checkpoints_dir = resolve_path(config["paths"]["checkpoints"])
    joblib.dump(vectorizer, checkpoints_dir / "tfidf_vectorizer.joblib")
    joblib.dump(best_model, checkpoints_dir / "baseline_lr.joblib")

    save_json({"trials": trials, "best": best, "vectorizer_seconds": vectorizer_seconds}, config["paths"]["logs"] + "/baseline_tuning.json")
    save_json(best, config["paths"]["metrics"] + "/baseline_lr_val.json")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    c_values = [trial["C"] for trial in trials]
    f1_values = [trial["macro_f1"] for trial in trials]
    auc_values = [trial["roc_auc"] for trial in trials]
    ax.plot(c_values, f1_values, marker="o", label="Macro-F1")
    ax.plot(c_values, auc_values, marker="s", label="ROC-AUC")
    ax.set_xscale("log")
    ax.set_xlabel("Logistic Regression C")
    ax.set_ylabel("Validation Score")
    ax.set_title("Baseline Validation Tuning")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(resolve_path(config["paths"]["figures"] + "/baseline_tuning.png"), dpi=160)
    plt.close(fig)
    logging.info("Best baseline: C=%.2f, val_macro_f1=%.4f, val_auc=%.4f", best["C"], best["macro_f1"], best["roc_auc"])


if __name__ == "__main__":
    main()
