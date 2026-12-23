import argparse
import json

import joblib
import numpy as np
import torch
from nltk.stem import PorterStemmer

from data import encode_tokens, load_vocab
from models import build_model
from preprocess import load_stopwords, tokenize
from utils import get_device, load_config, resolve_path


def preprocess_text(text, stop_words, stemmer, stem_cache):
    return tokenize(text, stop_words, stemmer, stem_cache)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--model", default="baseline_lr", choices=["baseline_lr", "textcnn", "bilstm"])
    args = parser.parse_args()
    config = load_config()
    stop_words = load_stopwords()
    stemmer = PorterStemmer()
    stem_cache = {}
    tokens = preprocess_text(args.text, stop_words, stemmer, stem_cache)
    token_string = " ".join(tokens)

    if args.model == "baseline_lr":
        vectorizer = joblib.load(resolve_path(config["paths"]["checkpoints"] + "/tfidf_vectorizer.joblib"))
        model = joblib.load(resolve_path(config["paths"]["checkpoints"] + "/baseline_lr.joblib"))
        probability = float(model.predict_proba(vectorizer.transform([token_string]))[0, 1])
    else:
        device = get_device()
        vocab = load_vocab(config["paths"]["checkpoints"] + "/vocab.json")
        checkpoint = torch.load(
            resolve_path(config["paths"]["checkpoints"] + f"/{args.model}.pt"),
            map_location=device,
            weights_only=False,
        )
        build_config = {
            "deep": {
                "embedding_dim": checkpoint["deep_config"]["embedding_dim"],
                args.model: checkpoint["model_config"],
            }
        }
        model = build_model(args.model, checkpoint["vocab_size"], build_config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        encoded = torch.tensor([encode_tokens(tokens, vocab, checkpoint["max_len"])], dtype=torch.long, device=device)
        with torch.no_grad():
            probability = float(torch.sigmoid(model(encoded)).item())

    result = {
        "model": args.model,
        "text": args.text,
        "tokens": tokens,
        "label": "positive" if probability >= 0.5 else "negative",
        "positive_probability": round(probability, 6),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
