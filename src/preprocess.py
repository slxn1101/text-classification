import argparse
import csv
import logging
import re
import tarfile
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split

from utils import ensure_dirs, load_config, resolve_path, save_json, seed_everything

IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"

NEGATIONS = {
    "no",
    "not",
    "nor",
    "never",
    "none",
    "nobody",
    "nothing",
    "neither",
    "nowhere",
    "cannot",
    "can't",
    "don't",
    "doesn't",
    "didn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "won't",
    "wouldn't",
    "shouldn't",
    "couldn't",
    "ain't",
    "haven't",
    "hasn't",
    "hadn't",
    "mustn't",
    "mightn't",
    "needn't",
    "shan't",
}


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


def load_stopwords():
    try:
        return set(stopwords.words("english"))
    except LookupError:
        import nltk

        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def download_imdb(raw_dir):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted = raw_dir / "aclImdb"
    if (extracted / "train" / "pos").exists() and (extracted / "test" / "neg").exists():
        return extracted
    archive = raw_dir / "aclImdb_v1.tar.gz"
    if not archive.exists():
        logging.info("Downloading IMDB archive from %s", IMDB_URL)
        urllib.request.urlretrieve(IMDB_URL, archive)
        logging.info("Downloaded %.1f MB", archive.stat().st_size / 1024 / 1024)
    logging.info("Extracting IMDB archive")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(raw_dir)
    return extracted


def read_imdb_split(root, split):
    texts = []
    labels = []
    for folder, label in (("pos", 1), ("neg", 0)):
        folder_path = Path(root) / split / folder
        for path in sorted(folder_path.glob("*.txt")):
            texts.append(path.read_text(encoding="utf-8"))
            labels.append(label)
    return texts, labels


def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.lower()
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text)


def tokenize(text, stop_words, stemmer, stem_cache):
    tokens = clean_text(text)
    result = []
    for token in tokens:
        if token in stop_words and token not in NEGATIONS:
            continue
        stem = stem_cache.get(token)
        if stem is None:
            stem = stemmer.stem(token)
            stem_cache[token] = stem
        result.append(stem)
    return result


def write_rows(path, rows):
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["text", "tokens", "label"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "text": row["text"],
                    "tokens": " ".join(row["tokens"]),
                    "label": row["label"],
                }
            )


def summarize_split(name, labels):
    labels = np.asarray(labels)
    positive = int((labels == 1).sum())
    negative = int((labels == 0).sum())
    total = int(len(labels))
    return {
        "name": name,
        "samples": total,
        "positive": positive,
        "negative": negative,
        "positive_ratio": round(positive / total, 4),
    }


def plot_overview(splits, train_token_lengths, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names = list(splits.keys())
    positive = [splits[name]["positive"] for name in names]
    negative = [splits[name]["negative"] for name in names]
    x = np.arange(len(names))
    axes[0].bar(x - 0.18, positive, width=0.36, label="Positive", color="#4C78A8")
    axes[0].bar(x + 0.18, negative, width=0.36, label="Negative", color="#F58518")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([name.capitalize() for name in names])
    axes[0].set_ylabel("Samples")
    axes[0].set_title("Class Distribution by Split")
    axes[0].legend()
    for index, name in enumerate(names):
        axes[0].text(index - 0.18, positive[index] + 300, str(positive[index]), ha="center", fontsize=8)
        axes[0].text(index + 0.18, negative[index] + 300, str(negative[index]), ha="center", fontsize=8)

    axes[1].hist(train_token_lengths, bins=50, color="#54A24B", alpha=0.85)
    axes[1].axvline(np.mean(train_token_lengths), color="#E45756", linestyle="--", label="Mean")
    axes[1].set_xlabel("Token Count")
    axes[1].set_ylabel("Reviews")
    axes[1].set_title("Training Set Token Length Distribution")
    axes[1].legend()
    fig.tight_layout()
    output_path = resolve_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_dirs(config)
    seed_everything(config["seed"])
    setup_logging(config["paths"]["logs"] + "/preprocess.log")

    start = time.time()
    raw_dir = resolve_path(config["paths"]["data_raw"])
    logging.info("Loading IMDB dataset from %s", raw_dir)
    imdb_root = download_imdb(raw_dir)
    train_texts, y_train = read_imdb_split(imdb_root, "train")
    test_texts, y_test = read_imdb_split(imdb_root, "test")
    logging.info("Dataset loaded: train=%d, test=%d (%.1fs)", len(train_texts), len(test_texts), time.time() - start)

    val_ratio = config["data"]["val_ratio"]
    x_train, x_val, y_train, y_val = train_test_split(
        train_texts,
        y_train,
        test_size=val_ratio,
        stratify=y_train,
        random_state=config["seed"],
    )

    stop_words = load_stopwords()
    stemmer = PorterStemmer()
    stem_cache = {}

    def transform(texts, labels):
        rows = []
        for text, label in zip(texts, labels):
            tokens = tokenize(text, stop_words, stemmer, stem_cache)
            rows.append({"text": text, "tokens": tokens, "label": int(label)})
        return rows

    logging.info("Preprocessing training set (%d reviews)", len(x_train))
    train_rows = transform(x_train, y_train)
    logging.info("Preprocessing validation set (%d reviews)", len(x_val))
    val_rows = transform(x_val, y_val)
    logging.info("Preprocessing test set (%d reviews)", len(test_texts))
    test_rows = transform(test_texts, y_test)

    write_rows(config["paths"]["data_processed"] + "/train.csv", train_rows)
    write_rows(config["paths"]["data_processed"] + "/val.csv", val_rows)
    write_rows(config["paths"]["data_processed"] + "/test.csv", test_rows)

    train_lengths = np.asarray([len(row["tokens"]) for row in train_rows])
    all_lengths = {
        "train": train_lengths,
        "val": np.asarray([len(row["tokens"]) for row in val_rows]),
        "test": np.asarray([len(row["tokens"]) for row in test_rows]),
    }
    splits = {
        "train": summarize_split("train", y_train),
        "validation": summarize_split("validation", y_val),
        "test": summarize_split("test", y_test),
    }
    overview = {
        "dataset": "IMDB",
        "source": "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz",
        "seed": config["seed"],
        "val_ratio": val_ratio,
        "split_note": "Official 25,000 training reviews stratified into train/validation; official 25,000 test reviews held out for final evaluation only.",
        "splits": splits,
        "token_statistics": {
            name: {
                "mean": round(float(lengths.mean()), 2),
                "median": float(np.median(lengths)),
                "p95": round(float(np.percentile(lengths, 95)), 2),
                "max": int(lengths.max()),
                "min": int(lengths.min()),
            }
            for name, lengths in all_lengths.items()
        },
        "preprocessing": {
            "html_removed": True,
            "url_removed": True,
            "lowercase": True,
            "tokenizer": "regular expression English word tokenizer",
            "stopwords": "NLTK English stopwords, negations preserved",
            "stemming": "NLTK PorterStemmer",
            "negations_preserved": sorted(NEGATIONS),
            "vocabulary_source": "training split only",
        },
        "vocab_size_unique_train": len(set(token for row in train_rows for token in row["tokens"])),
        "preprocessing_seconds": round(time.time() - start, 2),
    }
    save_json(overview, config["paths"]["metrics"] + "/data_overview.json")
    plot_overview(splits, train_lengths, config["paths"]["figures"] + "/data_overview.png")
    logging.info("Data overview saved. Total time: %.1fs", time.time() - start)


if __name__ == "__main__":
    main()
