"""Stage 5: Baseline = Durchschnittspreis je (Modell, Baujahr), Fallback Modell -> Marke -> global."""
import numpy as np
import pandas as pd

from common import ROOT, evaluate_and_log, load_features, load_params, write_json


def fit_baseline(train: pd.DataFrame, cols: dict) -> dict:
    make, model, year, target = cols["make"], cols["model"], cols["year"], cols["target"]
    frame = train[[make, model, year, target]].astype({make: object, model: object})
    # Modellnamen sind nur mit der Marke eindeutig ("Andere" gibt es je Marke)
    levels = [[make, model, year], [make, model], [make]]
    return {
        "levels": [frame.groupby(k)[target].mean().reset_index() for k in levels],
        "global": float(frame[target].mean()),
    }


def predict_baseline(baseline: dict, df: pd.DataFrame, cols: dict) -> np.ndarray:
    pred = pd.Series(np.nan, index=range(len(df)))
    for table in baseline["levels"]:
        keys = [c for c in table.columns if c != cols["target"]]
        left = df[keys].astype({c: object for c in keys if c != cols["year"]})
        hit = left.merge(table, on=keys, how="left")[cols["target"]]
        pred = pred.fillna(hit)
    return pred.fillna(baseline["global"]).to_numpy()


def main():
    import mlflow

    cols = load_params()["columns"]
    frames, _ = load_features()
    baseline = fit_baseline(frames["train"], cols)
    model_file = ROOT / "models/baseline.json"
    write_json(model_file, {
        "levels": [t.to_dict(orient="records") for t in baseline["levels"]],
        "global": baseline["global"],
    })
    evaluate_and_log(
        "baseline",
        lambda df: predict_baseline(baseline, df, cols),
        {"fallback": "model+year > model > make > global"},
        [cols["make"], cols["model"], cols["year"]],
        frames,
        lambda: mlflow.log_artifact(str(model_file), "model"),
    )


if __name__ == "__main__":
    main()
