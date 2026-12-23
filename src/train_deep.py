import argparse
import copy
import logging
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader
from torch.nn import BCEWithLogitsLoss

from data import TextClassificationDataset, build_vocab, read_split, save_vocab
from models import build_model
from utils import ensure_dirs, get_device, load_config, resolve_path, save_json, seed_everything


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


def predict_loader(model, loader, device, criterion):
    model.eval()
    all_labels = []
    all_probs = []
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"].to(device)
            logits = model(input_ids)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits)
            total_loss += float(loss.item()) * labels.size(0)
            total_samples += labels.size(0)
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    labels_np = np.concatenate(all_labels)
    probs_np = np.concatenate(all_probs)
    return labels_np, probs_np, total_loss / max(total_samples, 1)


def run_training(config, model_name, exp_name, overrides=None, seed=None, log_path=None):
    config = copy.deepcopy(config)
    if overrides:
        for key, value in overrides.items():
            if key in config["deep"]["textcnn"] or key in config["deep"]["bilstm"]:
                config["deep"][model_name][key] = value
            else:
                config["deep"][key] = value
    run_seed = seed if seed is not None else config["seed"]
    ensure_dirs(config)
    seed_everything(run_seed)
    log_path = log_path or f"{config['paths']['logs']}/{exp_name}_train.log"
    setup_logging(log_path)

    processed_dir = config["paths"]["data_processed"]
    train_rows = read_split(processed_dir + "/train.csv")
    val_rows = read_split(processed_dir + "/val.csv")
    max_len = config["data"]["max_len"]
    vocab = build_vocab(
        [row["tokens"].split() for row in train_rows],
        min_freq=config["data"]["min_freq"],
        max_vocab=config["data"]["max_vocab"],
    )
    save_vocab(vocab, config["paths"]["checkpoints"] + "/vocab.json")
    logging.info("Vocabulary size: %d (built from training split only)", len(vocab))

    train_dataset = TextClassificationDataset(train_rows, vocab, max_len)
    val_dataset = TextClassificationDataset(val_rows, vocab, max_len)
    batch_size = config["deep"]["batch_size"]
    generator = torch.Generator()
    generator.manual_seed(run_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    device = get_device()
    model = build_model(model_name, len(vocab), config).to(device)
    model_config = config["deep"][model_name]
    epoch_count = int(config["deep"]["epochs"])
    patience_limit = int(config["deep"]["patience"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(model_config["lr"]),
        weight_decay=float(config["deep"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(config["deep"]["scheduler_factor"]),
        patience=int(config["deep"]["scheduler_patience"]),
    )
    criterion = BCEWithLogitsLoss()

    logging.info(
        "Experiment=%s | model=%s | device=%s | params=%d | epochs=%d | batch=%d | lr=%s",
        exp_name,
        model_name,
        device,
        sum(parameter.numel() for parameter in model.parameters()),
        epoch_count,
        batch_size,
        model_config["lr"],
    )
    logging.info("Model config: %s", model_config)

    history = []
    best_f1 = -1.0
    best_epoch = 0
    best_metrics = None
    stale_epochs = 0
    checkpoint_path = resolve_path(f"{config['paths']['checkpoints']}/{exp_name}.pt")
    started = time.perf_counter()

    for epoch in range(1, epoch_count + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["deep"]["grad_clip"]))
            optimizer.step()
            total_loss += float(loss.item()) * labels.size(0)
            predictions = (torch.sigmoid(logits) >= 0.5).float()
            total_correct += int((predictions == labels).sum().item())
            total_samples += labels.size(0)

        val_labels, val_probs, val_loss = predict_loader(model, val_loader, device, criterion)
        val_metrics = evaluate_predictions(val_labels, val_probs)
        train_loss = total_loss / max(total_samples, 1)
        train_accuracy = total_correct / max(total_samples, 1)
        scheduler.step(val_metrics["macro_f1"])
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_seconds = time.perf_counter() - epoch_start

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "seconds": round(epoch_seconds, 2),
        }
        history.append(record)
        logging.info(
            "Epoch %02d | lr=%.6g | train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f f1=%.4f auc=%.4f | %.1fs",
            epoch,
            current_lr,
            train_loss,
            train_accuracy,
            val_loss,
            val_metrics["accuracy"],
            val_metrics["macro_f1"],
            val_metrics["roc_auc"],
            epoch_seconds,
        )

        if val_metrics["macro_f1"] > best_f1 + 1e-6:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_metrics = val_metrics
            stale_epochs = 0
            checkpoint = {
                "model_name": model_name,
                "model_config": model_config,
                "deep_config": config["deep"],
                "vocab_size": len(vocab),
                "max_len": max_len,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "model_state_dict": model.state_dict(),
            }
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, checkpoint_path)
            logging.info("Saved best checkpoint at epoch %d (val_macro_f1=%.4f)", epoch, best_f1)
        else:
            stale_epochs += 1
            if stale_epochs >= patience_limit:
                logging.info("Early stopping after %d stale epochs", stale_epochs)
                break

    elapsed = time.perf_counter() - started
    summary = {
        "experiment": exp_name,
        "model": model_name,
        "seed": run_seed,
        "device": str(device),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "vocab_size": len(vocab),
        "max_len": max_len,
        "best_epoch": best_epoch,
        "best_val_metrics": best_metrics,
        "epochs_ran": len(history),
        "early_stopped": len(history) < epoch_count,
        "total_seconds": round(elapsed, 2),
        "model_config": model_config,
        "history": history,
    }
    save_json(summary, f"{config['paths']['metrics']}/{exp_name}_val.json")
    save_json(summary, f"{config['paths']['logs']}/{exp_name}_history.json")
    logging.info(
        "Finished %s: best_epoch=%d val_acc=%.4f val_macro_f1=%.4f val_auc=%.4f total=%.1fs",
        exp_name,
        best_epoch,
        best_metrics["accuracy"],
        best_metrics["macro_f1"],
        best_metrics["roc_auc"],
        elapsed,
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", required=True, choices=["textcnn", "bilstm"])
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--num-filters", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    overrides = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.dropout is not None:
        overrides["dropout"] = args.dropout
    if args.hidden_dim is not None:
        overrides["hidden_dim"] = args.hidden_dim
    if args.num_filters is not None:
        overrides["num_filters"] = args.num_filters
    if args.patience is not None:
        overrides["patience"] = args.patience
    exp_name = args.exp_name or args.model
    run_training(config, args.model, exp_name, overrides=overrides, seed=args.seed)


if __name__ == "__main__":
    main()
