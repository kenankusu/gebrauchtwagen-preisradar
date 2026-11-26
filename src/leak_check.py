"""Stage 8: dasselbe LightGBM auf zeilenweisem Split OHNE Deduplizierung."""
import pandas as pd
from sklearn.model_selection import train_test_split

from common import ROOT, load_params, metrics, read_json, start_run, write_json
from features import fit_features, transform
from train_lgbm import fit_lgbm


def main():
    import mlflow

    params = load_params()
    shares, seed, target = params["split"], params["seed"], params["columns"]["target"]
    df = pd.read_parquet(ROOT / "data/prepared/prepared.parquet")  # transform() nimmt keine Verkäuferspalten mit
    rest, test = train_test_split(df, test_size=shares["test"], random_state=seed)
    train, calib = train_test_split(
        rest, test_size=shares["calib"] / (shares["train"] + shares["calib"]), random_state=seed)

    spec = fit_features(train, params)
    frames = {}
    for name, part in (("train", train), ("calib", calib), ("test", test)):
        frames[name], features = transform(part, spec, params)
    _, predict = fit_lgbm(frames, features, params)

    leaky = metrics(frames["test"][target], predict(frames["test"]))
    clean = read_json("reports/lgbm/metrics.json")["test"]
    exact_key = params["dedup"]["exact_key"]
    group_key = params["dedup"]["group_key"]
    # Restrisiko im sauberen Split: gleiches Fahrzeug (ohne PLZ) in Train und Test
    vehicle_key = [c for c in group_key if c != params["columns"]["zip"]]
    split_dir = ROOT / "data/split"
    clean_train = pd.read_parquet(split_dir / "train.parquet", columns=vehicle_key).set_index(vehicle_key)
    clean_test = pd.read_parquet(split_dir / "test.parquet", columns=vehicle_key).set_index(vehicle_key)
    result = {
        "leaky_test": leaky,
        "clean_test": clean,
        "mae_clean_minus_leaky": round(clean["mae"] - leaky["mae"], 2),
        # Anteil der Test-Zeilen, deren Zwilling im Training liegt
        "leaky_test_rows_with_exact_twin_in_train": round(float(
            test.set_index(exact_key).index.isin(train.set_index(exact_key).index).mean()), 4),
        "leaky_test_rows_with_group_twin_in_train": round(float(
            test.set_index(group_key).index.isin(train.set_index(group_key).index).mean()), 4),
        "clean_test_rows_with_same_vehicle_in_train_ignoring_zip": round(float(
            clean_test.index.isin(clean_train.index).mean()), 4),
    }
    write_json("reports/leak_check.json", result)
    with start_run("leak_check_lgbm") as run:
        mlflow.log_params({**params["lgbm"], "seed": seed, "split": "row_wise_without_dedup"})
        mlflow.log_metrics({f"test_{k}": v for k, v in leaky.items()})
        mlflow.log_artifact(str(ROOT / "reports/leak_check.json"))
    print(result, "run_id:", run.info.run_id)


if __name__ == "__main__":
    main()
