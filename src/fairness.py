import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from common import ROOT
from features import transform


GROUPS = {
    "Marke": "make",
    "Kraftstoff": "fuel_type",
    "Karosserie": "body_type",
    "Portal": "source_portal",
}
PRICE_BINS = [0, 5_000, 15_000, 30_000, np.inf]
PRICE_LABELS = ["unter 5.000 €", "5.000–14.999 €", "15.000–29.999 €", "ab 30.000 €"]


def save_metric_plot(
    result: pd.DataFrame,
    metric: str,
    overall: float,
    min_group_size: int,
    output_path: Path,
    title: str,
    axis_label: str,
    format_value,
) -> None:
    dimensions = ["Marke", "Kraftstoff", "Karosserie", "Preissegment", "Portal"]
    visible = result[result["n"] >= min_group_size]
    panel_counts = [max(1, int((visible["group_type"] == dimension).sum())) for dimension in dimensions]
    figure_height = max(9, sum(panel_counts) * 0.28 + len(dimensions) * 1.4)
    figure, axes = plt.subplots(
        len(dimensions),
        1,
        figsize=(13, figure_height),
        gridspec_kw={"height_ratios": panel_counts},
    )
    for axis, dimension in zip(axes, dimensions, strict=True):
        part = visible[visible["group_type"] == dimension].sort_values(metric, ascending=True)
        values = part[metric].to_numpy(dtype=float)
        labels = [f"{name} (n={count})" for name, count in zip(part["group"], part["n"], strict=True)]
        colors = ["#c95b4b" if value > overall else "#327da8" for value in values]
        bars = axis.barh(labels, values, color=colors, height=0.72)
        axis.axvline(overall, color="#333333", linestyle="--", linewidth=1.2,
                     label=f"Gesamt: {format_value(overall)}")
        axis.set_title(dimension, loc="left", fontsize=11, fontweight="bold")
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", labelsize=8)
        for bar, value in zip(bars, values, strict=True):
            axis.annotate(
                format_value(value),
                (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=7,
            )
        axis.legend(loc="lower right", fontsize=8, frameon=False)
    figure.suptitle(title, fontsize=15, fontweight="bold")
    figure.supxlabel(axis_label)
    figure.tight_layout(rect=(0, 0.02, 1, 0.98))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def grouped_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(["group_type", "group"], observed=True).agg(
        n=("abs_error_eur", "size"),
        mae_eur=("abs_error_eur", "mean"),
        medae_eur=("abs_error_eur", "median"),
        p90_abs_error_eur=("abs_error_eur", lambda values: values.quantile(0.9)),
        mape_percent=("abs_error_percent", "mean"),
        mean_signed_error_eur=("signed_error_eur", "mean"),
    ).reset_index()


def evaluate_fairness(root: Path = ROOT, min_group_size: int = 30) -> dict:
    if min_group_size < 1:
        raise ValueError("min_group_size muss mindestens 1 sein")

    params = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))
    features = json.loads(
        (root / "data/features/features.json").read_text(encoding="utf-8"))
    split_test = pd.read_parquet(root / "data/split/test.parquet")
    target = params["columns"]["target"]
    if "source_portal" not in split_test:
        raise ValueError("source_portal fehlt im Original-Testsplit")
    spec = json.loads(
        (root / "data/features/spec.json").read_text(encoding="utf-8"))
    test, generated_features = transform(split_test, spec, params)
    if not features or generated_features != features:
        raise ValueError("Testdaten und Featureliste passen nicht zusammen; DVC-Pipeline ausführen")
    test["source_portal"] = split_test["source_portal"].to_numpy()

    model = joblib.load(root / "models/lgbm.joblib")
    predictions = np.asarray(model.predict(test[features]), dtype=float)
    if params["train"]["target_log"]:
        predictions = np.exp(predictions)
    actual = test[target].to_numpy(dtype=float)
    if np.any(actual <= 0):
        raise ValueError("MAPE kann nur für positive tatsächliche Preise berechnet werden")

    evaluation = pd.DataFrame({
        "actual_eur": actual,
        "predicted_eur": predictions,
        "abs_error_eur": np.abs(actual - predictions),
        "abs_error_percent": np.abs(actual - predictions) / actual * 100,
        "signed_error_eur": predictions - actual,
    })
    for label, column in GROUPS.items():
        evaluation["group_type"] = label
        evaluation["group"] = split_test[column].astype("string").fillna("unbekannt").to_numpy()
        grouped = grouped_metrics(evaluation)
        if label == "Marke":
            metric_frames = [grouped]
        else:
            metric_frames.append(grouped)

    evaluation["group_type"] = "Preissegment"
    evaluation["group"] = pd.cut(
        evaluation["actual_eur"], bins=PRICE_BINS, labels=PRICE_LABELS, right=False
    ).astype("string")
    price_groups = grouped_metrics(evaluation)
    metric_frames.append(price_groups)

    result = pd.concat(metric_frames, ignore_index=True)
    overall_medae = float(evaluation["abs_error_eur"].median())
    overall_p90 = float(evaluation["abs_error_eur"].quantile(0.9))
    overall_bias = float(evaluation["signed_error_eur"].mean())
    overall_mae = float(evaluation["abs_error_eur"].mean())
    overall_mape = float(evaluation["abs_error_percent"].mean())
    result["overall_mae_eur"] = overall_mae
    result["mae_gap_vs_overall_eur"] = result["mae_eur"] - overall_mae
    result["overall_medae_eur"] = overall_medae
    result["overall_p90_abs_error_eur"] = overall_p90
    result["overall_signed_error_eur"] = overall_bias
    result["overall_mape_percent"] = overall_mape
    result["mape_gap_vs_overall_pp"] = result["mape_percent"] - overall_mape
    result["below_min_group_size"] = result["n"] < min_group_size
    result = result.sort_values(
        ["group_type", "mae_eur"], ascending=[True, False], kind="stable"
    ).reset_index(drop=True)

    sufficiently_sized = result[result["n"] >= min_group_size]
    top_by_mae = sufficiently_sized.sort_values("mae_eur", ascending=False).head(5)
    top_by_mape = sufficiently_sized.sort_values("mape_percent", ascending=False).head(5)
    top_overpredict = sufficiently_sized.sort_values(
        "mean_signed_error_eur", ascending=False
    ).head(5)
    top_underpredict = sufficiently_sized.sort_values(
        "mean_signed_error_eur", ascending=True
    ).head(5)

    intersection = pd.DataFrame({
        "group_type": "Portal x Preissegment",
        "group": (
            split_test["source_portal"].astype("string").fillna("unbekannt").to_numpy()
            + " | "
            + pd.cut(
                evaluation["actual_eur"],
                bins=PRICE_BINS,
                labels=PRICE_LABELS,
                right=False,
            ).astype("string").to_numpy()
        ),
        **{column: evaluation[column].to_numpy() for column in (
            "abs_error_eur", "abs_error_percent", "signed_error_eur"
        )},
    })
    intersection_metrics = grouped_metrics(intersection)

    output_dir = root / "reports/fairness"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "lgbm_group_metrics.csv"
    result.to_csv(csv_path, index=False, float_format="%.2f", lineterminator="\n")
    intersection_metrics["below_min_group_size"] = (
        intersection_metrics["n"] < min_group_size
    )
    intersection_metrics.to_csv(
        output_dir / "lgbm_portal_by_price_segment.csv",
        index=False,
        float_format="%.2f",
        lineterminator="\n",
    )
    save_metric_plot(
        result,
        "mae_eur",
        overall_mae,
        min_group_size,
        output_dir / "mae_by_group.png",
        "LightGBM: MAE nach Fahrzeuggruppe",
        "Mittlerer absoluter Fehler in Euro",
        lambda value: f"{value:,.0f} €".replace(",", "."),
    )
    save_metric_plot(
        result,
        "mape_percent",
        overall_mape,
        min_group_size,
        output_dir / "mape_by_group.png",
        "LightGBM: MAPE nach Fahrzeuggruppe",
        "Mittlerer absoluter prozentualer Fehler",
        lambda value: f"{value:.1f}%",
    )
    summary = {
        "model": "models/lgbm.joblib",
        "evaluation_split": "test",
        "n_test": len(evaluation),
        "overall_mae_eur": round(overall_mae, 2),
        "overall_medae_eur": round(overall_medae, 2),
        "overall_p90_abs_error_eur": round(overall_p90, 2),
        "overall_mape_percent": round(overall_mape, 2),
        "overall_mean_signed_error_eur": round(overall_bias, 2),
        "group_metrics_csv": "lgbm_group_metrics.csv",
        "portal_by_price_segment_csv": "lgbm_portal_by_price_segment.csv",
        "mae_plot": "mae_by_group.png",
        "mape_plot": "mape_by_group.png",
        "min_group_size_for_ranked_findings": min_group_size,
        "price_segment_bins_eur": [0, 5000, 15000, 30000, None],
        "top_groups_by_mae": top_by_mae[
            ["group_type", "group", "n", "mae_eur", "mae_gap_vs_overall_eur"]
        ].round(2).to_dict(orient="records"),
        "top_groups_by_mape": top_by_mape[
            ["group_type", "group", "n", "mape_percent", "mape_gap_vs_overall_pp"]
        ].round(2).to_dict(orient="records"),
        "top_overpredict_groups": top_overpredict[
            ["group_type", "group", "n", "mean_signed_error_eur"]
        ].round(2).to_dict(orient="records"),
        "top_underpredict_groups": top_underpredict[
            ["group_type", "group", "n", "mean_signed_error_eur"]
        ].round(2).to_dict(orient="records"),
        "small_group_count": int((result["n"] < min_group_size).sum()),
        "interpretation": (
            "Fehlerunterschiede zwischen Fahrzeuggruppen, keine Personen-Fairnessmessung. "
            "Die Stichprobe ist je Marke begrenzt und nicht marktrepräsentativ; kleine Gruppen "
            "sind deskriptiv und ihre Kennzahlen schwanken stärker. MAPE gewichtet günstige "
            "Fahrzeuge relativ stärker; gemeinsam mit MAE interpretieren."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


def main() -> None:
    result = evaluate_fairness()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
