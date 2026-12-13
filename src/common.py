"""Gemeinsames: Parameter, Datei-IO, Metriken, MLflow-Lauf."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "calib", "test")


def load_params() -> dict:
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))


def write_json(path, obj) -> None:
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def write_parquet(df: pd.DataFrame, path) -> None:
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = np.abs(y_true - y_pred)
    return {
        "mae": round(float(err.mean()), 2),
        "mape": round(float((err / y_true).mean() * 100), 2),
        "medae": round(float(np.median(err)), 2),
    }


def mae_by(frame: pd.DataFrame, column: str, abs_err, top=None) -> pd.DataFrame:
    """MAE je Ausprägung, nach Häufigkeit sortiert."""
    g = pd.DataFrame({column: frame[column].astype(object).fillna("unbekannt"), "abs_err": abs_err})
    out = g.groupby(column).abs_err.agg(n="size", mae="mean").sort_values("n", ascending=False)
    return (out.head(top) if top else out).round(2).reset_index()


def load_features():
    """({split: DataFrame}, Feature-Liste). Die Frames enthalten zusätzlich Ziel und Benchmark."""
    frames = {s: pd.read_parquet(ROOT / f"data/features/{s}.parquet") for s in SPLITS}
    return frames, read_json("data/features/features.json")


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def data_hashes() -> dict:
    """md5 von Rohdaten und Features aus dvc.lock (während `dvc repro` bereits aktuell)."""
    lock_file = ROOT / "dvc.lock"
    if not lock_file.exists():
        return {}
    stages = yaml.safe_load(lock_file.read_text(encoding="utf-8"))["stages"]
    out = {}
    for tag, stage, kind, path in (
        ("data_raw_md5", "prepare", "deps", load_params()["data"]["raw"]),
        ("data_features_md5", "features", "outs", "data/features"),
    ):
        for item in stages.get(stage, {}).get(kind, []):
            if item["path"] == path:
                out[tag] = item["md5"]
    return out


def start_run(name: str):
    # MLflow 3 verlangt für den Datei-Store (./mlruns) ein explizites Opt-in
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    cfg = load_params()["mlflow"]
    mlflow.set_tracking_uri((ROOT / cfg["tracking_dir"]).as_uri())
    mlflow.set_experiment(cfg["experiment"])
    run = mlflow.start_run(run_name=name)
    mlflow.set_tags({
        "git_commit": git("rev-parse", "HEAD"),
        # nur Code/Konfiguration zählen; dvc.lock und Metriken ändern sich während repro
        "git_dirty": bool(git("status", "--porcelain", "--", "src", "params.yaml", "dvc.yaml")),
        **data_hashes(),
    })
    return run


def evaluate_and_log(name: str, predict, params: dict, features: list, frames: dict, log_model, additional_metrics: dict | None = None) -> dict:
    """Ein Trainingslauf: Metriken auf calib und (einmal) test, CSVs, metrics.json, MLflow."""
    import mlflow

    p = load_params()
    target, out = p["columns"]["target"], f"reports/{name}"
    result, preds = {}, {}
    for split in ("calib", "test"):
        preds[split] = predict(frames[split])
        result[split] = metrics(frames[split][target], preds[split])
    if additional_metrics:
        result.update(additional_metrics)

    test = frames["test"]
    err = np.abs(test[target].to_numpy() - preds["test"])
    (ROOT / out).mkdir(parents=True, exist_ok=True)
    mae_by(test, p["columns"]["make"], err, p["evaluate"]["top_makes"]).to_csv(ROOT / out / "mae_make.csv", index=False, lineterminator="\n")
    mae_by(test, p["columns"]["body"], err).to_csv(ROOT / out / "mae_body_type.csv", index=False, lineterminator="\n")
    write_json(f"{out}/metrics.json", result)
    write_json(f"{out}/features.json", features)

    with start_run(name) as run:
        mlflow.log_params({"model_type": name, "seed": p["seed"], "n_features": len(features), **params})
        logged_metrics = {
            f"{s}_{k}": v
            for s, m in result.items()
            if isinstance(m, dict)
            for k, v in m.items()
            if isinstance(v, (int, float))
        }
        mlflow.log_metrics(logged_metrics)
        for file in ("mae_make.csv", "mae_body_type.csv", "features.json"):
            mlflow.log_artifact(str(ROOT / out / file))
        log_model()
        write_json(f"{out}/run.json", {"run_id": run.info.run_id})
    print(name, result, "run_id:", run.info.run_id)
    return result
