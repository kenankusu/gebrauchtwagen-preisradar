"""Stage 1: DE-Filter, Plausibilität, Textreparatur, equipment bereinigen."""
import json
import re

import ftfy
import numpy as np
import pandas as pd

from common import ROOT, load_params, write_json, write_parquet


def fix_text(value: str) -> str:
    return ftfy.fix_text(value, unescape_html=True).strip()


def clean_equipment(raw, cfg: dict) -> str:
    """Beide Portalformate (Liste bzw. {Kategorie: Liste}) -> JSON-Liste; Kaputtes -> '[]'."""
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            data = [item for group in data.values() for item in group]
        items = {fix_text(item) for item in data}
    except (TypeError, ValueError):
        return "[]"
    if items & set(cfg["equipment_broken_markers"]):
        return "[]"
    synonyms = cfg["equipment_synonyms"]
    return json.dumps(sorted({synonyms.get(i, i) for i in items if i}), ensure_ascii=False)


def normalize_fuel(value, rules: list):
    if pd.isna(value):
        return value
    return next(label for pattern, label in rules if re.search(pattern, value, re.IGNORECASE))


def prepare(df: pd.DataFrame, params: dict):
    cols, cfg = params["columns"], params["prepare"]
    counts = {"raw": len(df)}
    df = df[df[cols["country"]] == cfg["country"]].copy()
    counts["after_country_filter"] = len(df)

    keep = (
        df[cols["target"]].between(cfg["price_min"], cfg["price_max"])
        & df[cols["year"]].between(cfg["year_min"], cfg["year_max"])
        & df[cols["mileage"]].between(cfg["mileage_min"], cfg["mileage_max"])
    )
    df = df[keep].reset_index(drop=True)
    counts["after_plausibility"] = len(df)

    for c in cols["text"]:
        if c in df:
            fixed = {v: fix_text(v) for v in df[c].dropna().unique()}
            df[c] = df[c].map(fixed).replace("", np.nan)
    if cols["zip"] in df:
        df[cols["zip"]] = df[cols["zip"]].fillna("").str.strip()

    df[cols["make"]] = df[cols["make"]].replace(cfg["make_aliases"])
    df[cols["fuel"]] = df[cols["fuel"]].map(lambda v: normalize_fuel(v, cfg["fuel_rules"]))
    df.loc[df[cols["power"]] < cfg["power_kw_min"], cols["power"]] = np.nan
    df[cols["equipment"]] = df[cols["equipment"]].map(lambda v: clean_equipment(v, cfg))
    counts["equipment_empty"] = int((df[cols["equipment"]] == "[]").sum())
    return df, counts


def main():
    params = load_params()
    df = pd.read_parquet(ROOT / params["data"]["raw"])
    expected = (params["data"]["expected_rows"], params["data"]["expected_cols"])
    if df.shape != expected:
        print(f"WARNUNG: Rohdaten {df.shape}, erwartet {expected}")
    out, counts = prepare(df, params)
    write_parquet(out, "data/prepared/prepared.parquet")
    write_json("reports/prepare_report.json", {"raw_columns": df.shape[1], **counts})
    print(counts)


if __name__ == "__main__":
    main()
