"""Stage 4: Features. Alles Gelernte (Top-Ausstattungen, Kategorien) kommt nur aus Train."""
import json
from collections import Counter

import pandas as pd

from common import ROOT, SPLITS, load_params, write_json, write_parquet


def fit_features(train: pd.DataFrame, params: dict) -> dict:
    cols = params["columns"]
    counts = Counter(item for v in train[cols["equipment"]] for item in json.loads(v))
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))  # stabil bei Gleichstand
    categorical = [cols[c] for c in ("make", "model", "fuel", "transmission", "body")]
    make_model_pairs = train[[cols["make"], cols["model"]]].dropna().drop_duplicates()
    return {
        "equipment": [name for name, _ in ranked[: params["features"]["top_n_equipment"]]],
        "categories": {c: sorted(train[c].dropna().unique().tolist()) for c in categorical},
        "models_by_make": {
            make: sorted(models)
            for make, models in make_model_pairs.groupby(cols["make"], sort=True)[cols["model"]]
        },
    }


def transform(df: pd.DataFrame, spec: dict, params: dict):
    """(Frame, Feature-Liste). Der Frame trägt zusätzlich Ziel, Benchmark und group_id."""
    cols = params["columns"]
    x = {}
    for c, categories in spec["categories"].items():
        # in Train unbekannte Werte werden NaN
        x[c] = pd.Categorical(df[c].where(df[c].isin(categories)), categories=categories)
    age = params["features"]["reference_year"] - df[cols["year"]]
    x[cols["year"]] = df[cols["year"]]
    x["vehicle_age"] = age
    x[cols["mileage"]] = df[cols["mileage"]]
    x["km_per_year"] = df[cols["mileage"]] / age.clip(lower=1)
    x[cols["power"]] = df[cols["power"]]
    owned = [set(json.loads(v)) for v in df[cols["equipment"]]]
    x["equipment_known"] = [int(bool(s)) for s in owned]
    for name in spec["equipment"]:
        x[f"eq_{name}"] = [int(name in s) for s in owned]

    out = pd.DataFrame(x, index=df.index)
    feature_list = list(out.columns)
    for c in (cols["target"], cols["benchmark"], "group_id"):
        if c in df:
            out[c] = df[c]
    return out.reset_index(drop=True), feature_list


def main():
    params = load_params()
    parts = {s: pd.read_parquet(ROOT / f"data/split/{s}.parquet") for s in SPLITS}
    spec = fit_features(parts["train"], params)
    for name, frame in parts.items():
        out, feature_list = transform(frame, spec, params)
        write_parquet(out, f"data/features/{name}.parquet")
    write_json("data/features/features.json", feature_list)
    write_json("data/features/spec.json", spec)
    print(len(feature_list), "Features;", "Ausstattung:", spec["equipment"])


if __name__ == "__main__":
    main()
