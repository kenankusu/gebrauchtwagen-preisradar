"""Stage 2: Dubletten entfernen, group_id vergeben, Verkäuferdaten löschen."""
import hashlib

import pandas as pd

from common import ROOT, load_params, write_json, write_parquet


def group_ids(df: pd.DataFrame, key: list, length: int) -> list:
    parts = df[key].astype(object).fillna("").astype(str).agg("|".join, axis=1)  # pandas 3: astype(str) behält NaN
    return [hashlib.sha1(s.encode("utf-8")).hexdigest()[:length] for s in parts]


def dedup(df: pd.DataFrame, params: dict):
    cols, cfg = params["columns"], params["dedup"]
    out = df.drop_duplicates(subset=cfg["exact_key"]).reset_index(drop=True)
    out["group_id"] = group_ids(out, cfg["group_key"], cfg["hash_len"])

    # Restrisiko messen: gleiche Fahrzeugdaten ohne PLZ, aber in verschiedenen Gruppen
    no_zip = [c for c in cfg["group_key"] if c != cols["zip"]]
    cross = out.groupby(no_zip, dropna=False).group_id.nunique()

    report = {
        "rows_before": len(df),
        "rows_after": len(out),
        "removed": len(df) - len(out),
        "duplicate_rate": round((len(df) - len(out)) / len(df), 4),
        "groups": int(out.group_id.nunique()),
        "rows_without_zip_before": int((df[cols["zip"]] == "").sum()),
        "removed_without_zip": int((df[cols["zip"]] == "").sum() - (out[cols["zip"]] == "").sum()),
        "same_vehicle_key_in_multiple_groups": int((cross > 1).sum()),
    }
    # DSGVO / Datenminimierung: direkt nach Nutzung der PLZ löschen
    out = out.drop(columns=cols["seller"] + cols["identifiers"], errors="ignore")
    return out, report


def main():
    params = load_params()
    out, report = dedup(pd.read_parquet(ROOT / "data/prepared/prepared.parquet"), params)
    write_parquet(out, "data/dedup/dedup.parquet")
    write_json("reports/dedup_report.json", report)
    print(report)


if __name__ == "__main__":
    main()
