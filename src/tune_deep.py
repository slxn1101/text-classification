import json

import train_deep
from utils import ensure_dirs, load_config, resolve_path, save_json


def main():
    config = load_config()
    ensure_dirs(config)
    results = {}
    for model_name, trial_key in (("textcnn", "textcnn_trials"), ("bilstm", "bilstm_trials")):
        model_results = []
        for trial in config["tuning"][trial_key]:
            overrides = {key: value for key, value in trial.items() if key != "name"}
            summary = train_deep.run_training(
                config,
                model_name,
                exp_name=f"tune_{trial['name']}",
                overrides=overrides,
                seed=config["seed"],
            )
            model_results.append(
                {
                    "name": trial["name"],
                    "overrides": overrides,
                    "best_epoch": summary["best_epoch"],
                    "best_val_metrics": summary["best_val_metrics"],
                    "total_seconds": summary["total_seconds"],
                }
            )
        best = sorted(
            model_results,
            key=lambda item: (
                item["best_val_metrics"]["macro_f1"],
                item["best_val_metrics"]["roc_auc"],
            ),
            reverse=True,
        )[0]
        results[model_name] = {"trials": model_results, "best": best}
        print(json.dumps({"model": model_name, "best": best}, ensure_ascii=False, indent=2))
    save_json(results, config["paths"]["metrics"] + "/deep_tuning.json")


if __name__ == "__main__":
    main()
