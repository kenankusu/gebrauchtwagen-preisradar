"""Stage 7: Random Forest zum Vergleich (Kategorien ordinal kodiert)."""
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from common import ROOT, evaluate_and_log, load_features, load_params


def encode(df, features: list):
    x = df[features].copy()
    for c in x.select_dtypes("category"):
        x[c] = x[c].cat.codes  # unbekannt = -1; Kategorien sind aus Train fixiert
    return x


def main():
    import mlflow.sklearn

    params = load_params()
    target = params["columns"]["target"]
    log = params["train"]["target_log"]
    fwd, inv = (np.log, np.exp) if log else (np.asarray, np.asarray)
    frames, features = load_features()
    model = RandomForestRegressor(**params["rf"], random_state=params["seed"])
    model.fit(encode(frames["train"], features), fwd(frames["train"][target]))
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models/rf.joblib", compress=3)
    evaluate_and_log(
        "rf", lambda df: inv(model.predict(encode(df, features))),
        {**params["rf"], **params["train"]},
        features, frames,
        lambda: mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle"),
    )


if __name__ == "__main__":
    main()
