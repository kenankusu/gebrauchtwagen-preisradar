"""Stage 6: LightGBM, Early Stopping auf dem Kalibrierungssplit (nie auf Test)."""
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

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


def fit_quantile_models(frames: dict, features: list, params: dict):
    """Fit lower and upper LightGBM quantiles; return their euro predictions."""
    target = params["columns"]["target"]
    log = params["train"]["target_log"]
    fwd, inv = (np.log, np.exp) if log else (np.asarray, np.asarray)
    cfg = dict(params["lgbm"])
    stop = cfg.pop("early_stopping_rounds")
    lower_quantile = params["api"]["lower_quantile"]
    upper_quantile = params["api"]["upper_quantile"]
    if not 0 < lower_quantile < upper_quantile < 1:
        raise ValueError("quantiles must satisfy 0 < lower_quantile < upper_quantile < 1")
    models = {}
    for name, alpha in (
        ("lower", lower_quantile),
        ("upper", upper_quantile),
    ):
        model = lgb.LGBMRegressor(
            **cfg,
            objective="quantile",
            alpha=alpha,
            random_state=params["seed"],
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(
            frames["train"][features], fwd(frames["train"][target]),
            eval_X=frames["calib"][features], eval_y=fwd(frames["calib"][target]),
            eval_metric="quantile",
            callbacks=[lgb.early_stopping(stop, first_metric_only=True, verbose=False)],
        )
        models[name] = model

    def predict_interval(df):
        lower = inv(models["lower"].predict(df[features]))
        upper = inv(models["upper"].predict(df[features]))
        return lower, upper

    return models, predict_interval


def main():
    import mlflow.lightgbm

    params = load_params()
    frames, features = load_features()
    model, predict = fit_lgbm(frames, features, params)
    quantile_models, predict_interval = fit_quantile_models(frames, features, params)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models/lgbm.joblib")
    joblib.dump(quantile_models, ROOT / "models/lgbm_quantiles.joblib", compress=3)
    test = frames["test"]
    test_targets = test[params["columns"]["target"]].to_numpy(dtype=float)
    test_lower, test_upper = predict_interval(test)
    test_lower, test_upper = np.minimum(test_lower, test_upper), np.maximum(test_lower, test_upper)
    covered_rows = (test_targets >= test_lower) & (test_targets <= test_upper)
    group_coverage = pd.DataFrame({
        "group_id": test["group_id"].to_numpy(),
        "covered": covered_rows,
    }).groupby("group_id", sort=False)["covered"].all().mean()
    mean_width = float(np.mean(test_upper - test_lower))
    nominal_coverage = (
        params["api"]["upper_quantile"] - params["api"]["lower_quantile"])
    interval_metrics = {
        "price_interval": {
            "nominal_coverage": nominal_coverage,
            "mean_width_eur": round(mean_width, 2),
            "test_row_coverage": round(float(covered_rows.mean()), 4),
            "test_group_coverage": round(float(group_coverage), 4),
            "test_rows": len(test),
            "test_groups": int(test["group_id"].nunique()),
        }
    }
    evaluate_and_log(
        "lgbm", predict,
        {**params["lgbm"], **params["train"], "best_iteration": model.best_iteration_},
        features, frames,
        lambda: mlflow.lightgbm.log_model(model.booster_, name="model"),
        interval_metrics,
    )


if __name__ == "__main__":
    main()
