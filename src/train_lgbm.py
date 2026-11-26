"""Stage 6: LightGBM, Early Stopping auf dem Kalibrierungssplit (nie auf Test)."""
import joblib
import lightgbm as lgb
import numpy as np

from common import ROOT, evaluate_and_log, load_features, load_params


def fit_lgbm(frames: dict, features: list, params: dict):
    """(Modell, predict-Funktion in Euro)."""
    target = params["columns"]["target"]
    log = params["train"]["target_log"]
    fwd, inv = (np.log, np.exp) if log else (np.asarray, np.asarray)
    cfg = dict(params["lgbm"])
    stop = cfg.pop("early_stopping_rounds")
    model = lgb.LGBMRegressor(**cfg, random_state=params["seed"], deterministic=True,
                              force_col_wise=True, verbosity=-1)
    model.fit(
        frames["train"][features], fwd(frames["train"][target]),
        eval_X=frames["calib"][features], eval_y=fwd(frames["calib"][target]),
        eval_metric="l1",
        callbacks=[lgb.early_stopping(stop, first_metric_only=True, verbose=False)],
    )
    return model, lambda df: inv(model.predict(df[features]))


def main():
    import mlflow.lightgbm

    params = load_params()
    frames, features = load_features()
    model, predict = fit_lgbm(frames, features, params)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models/lgbm.joblib")
    evaluate_and_log(
        "lgbm", predict,
        {**params["lgbm"], **params["train"], "best_iteration": model.best_iteration_},
        features, frames,
        lambda: mlflow.lightgbm.log_model(model.booster_, name="model"),
    )


if __name__ == "__main__":
    main()
