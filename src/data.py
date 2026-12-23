import csv
import json
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset

from utils import resolve_path


def read_split(path):
    rows = []
    with open(resolve_path(path), "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append({"text": row["text"], "tokens": row["tokens"], "label": int(row["label"])})
    return rows


def build_vocab(token_lists, min_freq=2, max_vocab=50000):
    counter = Counter()
    for tokens in token_lists:
        counter.update(tokens)
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, freq in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        if freq < min_freq or len(vocab) >= max_vocab:
            continue
        vocab[token] = len(vocab)
    return vocab


def save_vocab(vocab, path):
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(vocab, file, ensure_ascii=False)
    return path


def load_vocab(path):
    with open(resolve_path(path), "r", encoding="utf-8") as file:
        return json.load(file)


def encode_tokens(tokens, vocab, max_len):
    ids = [vocab.get(token, 1) for token in tokens][:max_len]
    ids = ids + [0] * (max_len - len(ids))
    return ids


class TextClassificationDataset(Dataset):
    def __init__(self, rows, vocab, max_len):
        self.texts = [row["text"] for row in rows]
        self.labels = np.asarray([row["label"] for row in rows], dtype=np.float32)
        self.encoded = np.asarray(
            [encode_tokens(row["tokens"].split(), vocab, max_len) for row in rows],
            dtype=np.int64,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "input_ids": torch.from_numpy(self.encoded[index]),
            "label": torch.tensor(self.labels[index], dtype=torch.float32),
            "text": self.texts[index],
        }
