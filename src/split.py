"""Stage 3: gruppierter Split Train / Kalibrierung / Test nach group_id."""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from common import ROOT, load_params, write_json, write_parquet


def split(df: pd.DataFrame, shares: dict, seed: int) -> dict:
    def cut(frame, size):
        gss = GroupShuffleSplit(n_splits=1, test_size=size, random_state=seed)
        keep, out = next(gss.split(frame, groups=frame["group_id"]))
        return frame.iloc[keep], frame.iloc[out]

    rest, test = cut(df, shares["test"])
    train, calib = cut(rest, shares["calib"] / (shares["train"] + shares["calib"]))
    return {"train": train, "calib": calib, "test": test}


def main():
    params = load_params()
    parts = split(pd.read_parquet(ROOT / "data/dedup/dedup.parquet"), params["split"], params["seed"])
    for name, frame in parts.items():
        write_parquet(frame, f"data/split/{name}.parquet")
    total = sum(len(f) for f in parts.values())
    report = {n: {"rows": len(f), "share": round(len(f) / total, 4)} for n, f in parts.items()}
    write_json("reports/split_report.json", report)
    print(report)


if __name__ == "__main__":
    main()
