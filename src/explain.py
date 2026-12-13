import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml

from common import ROOT


def _price_from_model_output(value: float, params: dict) -> float:
    if params["train"]["target_log"]:
        return float(np.exp(value))
    return float(value)


def _select_examples(frame: pd.DataFrame, predictions_eur: np.ndarray) -> list[int]:
    selected = []
    for target_price in (18_000.0, 10_000.0):
        order = np.argsort(np.abs(predictions_eur - target_price))
        candidate = next((int(i) for i in order if int(i) not in selected), None)
        if candidate is not None:
            selected.append(candidate)
    if len(selected) < min(2, len(frame)):
        for i in np.argsort(predictions_eur):
            if int(i) not in selected:
                selected.append(int(i))
                if len(selected) == 2:
                    break
    return selected


def explain(root: Path = ROOT, sample_size: int = 2000, seed: int = 42) -> dict:
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1")

    params = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))
    features = json.loads(
        (root / "data/features/features.json").read_text(encoding="utf-8"))
    model = joblib.load(root / "models/lgbm.joblib")
    test = pd.read_parquet(root / "data/features/test.parquet")
    if not features or any(name not in test for name in features):
        raise ValueError("Testdaten und Featureliste passen nicht zusammen; DVC-Pipeline ausführen")

    x_test = test[features]
    rng = np.random.default_rng(seed)
    n_global = min(sample_size, len(x_test))
    global_idx = np.sort(rng.choice(len(x_test), size=n_global, replace=False))
    x_global = x_test.iloc[global_idx]

    explainer = shap.TreeExplainer(model)
    global_values = explainer(x_global, check_additivity=True)
    output_dir = root / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(11, 8))
    shap.plots.beeswarm(global_values, max_display=20, show=False)
    plt.title(f"Globale SHAP-Wichtigkeit – LightGBM (n={n_global})")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()

    importance = pd.DataFrame({
        "feature": x_global.columns,
        "mean_abs_shap_log_price": np.abs(global_values.values).mean(axis=0),
    }).sort_values("mean_abs_shap_log_price", ascending=False, kind="stable")
    importance.to_csv(
        output_dir / "shap_importance.csv",
        index=False,
        float_format="%.6f",
        lineterminator="\n",
    )
    top_importance = importance.head(20).sort_values(
        "mean_abs_shap_log_price", ascending=True
    )
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(
        top_importance["feature"],
        top_importance["mean_abs_shap_log_price"],
        color="#327da8",
    )
    axis.set_title("Globale SHAP-Wichtigkeit: mittlerer absoluter Beitrag")
    axis.set_xlabel("Mittlerer absoluter SHAP-Beitrag auf der Log-Preisskala")
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(output_dir / "shap_importance_bar.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    raw_predictions = np.asarray(model.predict(x_test, raw_score=True), dtype=float)
    predictions_eur = np.exp(raw_predictions) if params["train"]["target_log"] else raw_predictions
    selected = _select_examples(test, predictions_eur)
    examples = []
    for number, row_index in enumerate(selected, start=1):
        row = x_test.iloc[[row_index]]
        explanation = explainer(row, check_additivity=True)[0]
        prediction_eur = _price_from_model_output(raw_predictions[row_index], params)
        actual_eur = float(test.iloc[row_index][params["columns"]["target"]])
        example_path = output_dir / f"shap_example_{number}.png"
        shap.plots.waterfall(explanation, max_display=15, show=False)
        plt.title(f"SHAP-Einzelerklärung {number}: Modellpreis {prediction_eur:,.0f} €".replace(",", "."))
        plt.tight_layout()
        plt.savefig(example_path, dpi=180, bbox_inches="tight")
        plt.close()

        examples.append({
            "image": example_path.name,
            "test_row": int(row_index),
            "make": str(test.iloc[row_index][params["columns"]["make"]]),
            "model": str(test.iloc[row_index][params["columns"]["model"]]),
            "first_registration_year": int(test.iloc[row_index][params["columns"]["year"]]),
            "mileage_km": int(test.iloc[row_index][params["columns"]["mileage"]]),
            "actual_price_eur": round(actual_eur, 2),
            "predicted_price_eur": round(prediction_eur, 2),
            "base_value_log_price": float(np.asarray(explanation.base_values).item()),
            "note": "SHAP-Beiträge addieren sich auf der Log-Preisskala zur Modellvorhersage; sie sind keine Euro-Beträge.",
        })

    result = {
        "model": "models/lgbm.joblib",
        "source_split": "data/features/test.parquet",
        "global_sample_size": n_global,
        "seed": seed,
        "target_log": bool(params["train"]["target_log"]),
        "global_plot": "shap_summary.png",
        "global_importance_plot": "shap_importance_bar.png",
        "global_importance_csv": "shap_importance.csv",
        "examples": examples,
    }
    (output_dir / "shap_examples.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=2000,
                        help="Anzahl Testbeispiele für die globale Summary (Standard: 2000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed für reproduzierbare Auswahl der globalen Stichprobe")
    args = parser.parse_args()
    result = explain(sample_size=args.sample_size, seed=args.seed)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
