"""Drift-Check: Sehen die aktuellen Daten noch so aus wie die Trainingsdaten, und stimmen die Preise noch?

Zwei Prüfungen:
1. Eingabe-Drift: PSI (Population Stability Index) je Merkmal zwischen Referenz (Train) und aktuellen Daten.
2. Residual-Drift: Liegt zu den aktuellen Daten ein Preis vor, wird das Modell angewendet und der Fehler (MAPE)
   mit dem Testfehler verglichen.
Liegt ein Merkmal oder der Fehler über der Schwelle aus params.yaml, endet das Skript mit Exit-Code 1.

Aufruf:
    uv run python src/drift_check.py                       # Kontrolle: Train gegen Test
    uv run python src/drift_check.py --szenario elektro    # simulierte Marktverschiebung
    uv run python src/drift_check.py --extern              # echter Test: Plan-B-Datensatz (andere Marktphase)
    uv run python src/drift_check.py --log logs/requests.jsonl   # Anfragen an den Service
"""
import argparse
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, load_params, metrics, read_json, write_json

MISSING = "fehlt"
OTHER = "Sonstige"
EPS = 1e-4  # Untergrenze für Anteile, damit ln(0) nicht vorkommt

EXIT_OK, EXIT_DRIFT, EXIT_TOO_FEW = 0, 1, 2


# ---------- 1. Eingabe-Drift (PSI) ----------

def psi(expected: pd.Series, actual: pd.Series) -> float:
    """PSI aus zwei Anteils-Reihen (je Klasse ein Anteil): Summe (a - e) * ln(a / e)."""
    classes = expected.index.union(actual.index)
    e = expected.reindex(classes, fill_value=0.0).clip(lower=EPS)
    a = actual.reindex(classes, fill_value=0.0).clip(lower=EPS)
    return float(((a - e) * np.log(a / e)).sum())


def numeric_classes(reference: pd.Series, current: pd.Series, bins: int):
    """Beide Reihen in dieselben Klassen einteilen; Grenzen sind die Quantile der Referenz."""
    edges = np.unique(reference.dropna().quantile(np.linspace(0, 1, bins + 1)).to_numpy())
    edges[0], edges[-1] = -np.inf, np.inf  # Werte außerhalb des Trainingsbereichs mitzählen

    def cut(values: pd.Series) -> pd.Series:
        return pd.cut(values, edges).astype(object).fillna(MISSING).astype(str)

    return cut(reference), cut(current)


def categorical_classes(reference: pd.Series, current: pd.Series, top: int):
    """Häufigste Ausprägungen der Referenz behalten, alles andere wird 'Sonstige'."""
    keep = set(reference.dropna().value_counts().head(top).index)

    def group(values: pd.Series) -> pd.Series:
        values = values.astype(object)
        return values.where(values.isin(keep), OTHER).where(values.notna(), MISSING).astype(str)

    return group(reference), group(current)


def shares(classes: pd.Series) -> pd.Series:
    return classes.value_counts(normalize=True)


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, cfg: dict) -> dict:
    """PSI und Status je Merkmal. Status: stabil / beobachten / DRIFT."""
    rows = []
    for column in cfg["numeric"] + cfg["categorical"]:
        if column in cfg["numeric"]:
            ref, cur = numeric_classes(reference[column], current[column], cfg["bins"])
        else:
            ref, cur = categorical_classes(reference[column], current[column], cfg["top_categories"])
        value = psi(shares(ref), shares(cur))
        status = "DRIFT" if value > cfg["threshold"] else "beobachten" if value > cfg["warn"] else "stabil"
        rows.append({"feature": column, "psi": round(value, 4), "status": status})
    drifted = [r["feature"] for r in rows if r["status"] == "DRIFT"]
    return {
        "threshold": cfg["threshold"],
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drift": bool(drifted),
        "drifted_features": drifted,
        "features": rows,
    }


# ---------- 2. Residual-Drift (Modellfehler auf aktuellen Daten mit Preis) ----------

def residual_report(y_true, y_pred, reference_mape: float, max_ratio: float, max_bias_pct: float,
                    warn_bias_pct: float | None = None) -> dict:
    """Fehler auf aktuellen Daten gegen den Testfehler.

    Alarm, wenn die Streuung stark wächst (MAPE > max_ratio * Test-MAPE) oder wenn das Modell
    systematisch danebenliegt (mittlere Abweichung über max_bias_pct Prozent).
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    result = metrics(y_true, y_pred)
    ratio = result["mape"] / reference_mape
    # > 0: Modell schätzt im Mittel zu niedrig (echter Preis liegt über der Schätzung)
    bias = float(np.median((y_true - y_pred) / y_true) * 100)
    reasons = []
    if ratio > max_ratio:
        reasons.append("mape")
    if abs(bias) > max_bias_pct:
        reasons.append("bias")
    return {
        "rows": int(len(y_true)),
        **result,
        "median_error_pct": round(bias, 2),
        "reference_mape": reference_mape,
        "mape_ratio": round(ratio, 2),
        "max_mape_ratio": max_ratio,
        "max_median_error_pct": max_bias_pct,
        "drift": bool(reasons),
        "reasons": reasons,
        # wie beim PSI eine Vorstufe: Abweichung über der Warnschwelle, aber noch kein Alarm
        "status": "DRIFT" if reasons else "beobachten" if warn_bias_pct is not None and abs(bias) > warn_bias_pct else "stabil",
    }


def predict_prices(frame: pd.DataFrame, params: dict) -> np.ndarray:
    """Preis-Schätzung des trainierten LightGBM-Modells, gleiche Vorverarbeitung wie im Service."""
    import joblib

    from features import transform

    spec = read_json("data/features/spec.json")
    features = read_json("data/features/features.json")
    x, _ = transform(frame.reset_index(drop=True), spec, params)
    prediction = joblib.load(ROOT / "models/lgbm.joblib").predict(x[features])
    return np.exp(prediction) if params["train"]["target_log"] else prediction


def quality_check(current: pd.DataFrame, params: dict) -> dict | None:
    """Residual-Drift, falls genug Zeilen mit Preis vorliegen; sonst None."""
    cfg, target = params["drift"], params["columns"]["target"]
    if target not in current:
        return None
    priced = current[current[target].notna()]
    if len(priced) < cfg["min_rows"]:
        return None
    reference_mape = read_json("reports/lgbm/metrics.json")["test"]["mape"]
    report = residual_report(priced[target], predict_prices(priced, params), reference_mape,
                             cfg["max_mape_ratio"], cfg["max_median_error_pct"], cfg["warn_median_error_pct"])
    equipment = params["columns"]["equipment"]
    if (priced[equipment] == "[]").all():
        # Fairer Vergleich: Fehlt die Ausstattung in allen aktuellen Daten, ist das Modell schon deshalb schlechter.
        # Referenz dafür ist der Testsplit, dem die Ausstattung ebenfalls genommen wird.
        test = pd.read_parquet(ROOT / cfg["current"]).assign(**{equipment: "[]"})
        fair = residual_report(test[target], predict_prices(test, params), reference_mape,
                               cfg["max_mape_ratio"], cfg["max_median_error_pct"])
        report["test_without_equipment"] = {"mape": fair["mape"], "median_error_pct": fair["median_error_pct"]}
    return report


# ---------- Aktuelle Daten laden ----------

def read_request_log(path: Path) -> pd.DataFrame:
    """Erfolgreiche /estimate-Anfragen aus dem JSONL-Log des Service als Tabelle."""
    inputs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("path") == "/estimate" and entry.get("status_code") == 200 and isinstance(entry.get("input"), dict):
            inputs.append(entry["input"])
    return pd.DataFrame(inputs)


def translate_equipment(row, mapping: dict) -> str:
    """Englische Ausstattungslisten einer Zeile -> JSON-Liste mit unseren (deutschen) Namen."""
    names = set()
    for cell in row:
        try:
            items = ast.literal_eval(cell) if isinstance(cell, str) else []
        except (ValueError, SyntaxError):
            items = []
        for item in items:
            item = re.sub(r' \(\d+"\)$', "", str(item))  # 'Alloy wheels (19")' -> 'Alloy wheels'
            if item in mapping:
                names.add(mapping[item])
    return json.dumps(sorted(names), ensure_ascii=False)


def load_external(params: dict) -> pd.DataFrame:
    """Plan-B-Datensatz (AutoScout24, anderer Zeitpunkt) auf unsere Spalten und Filter bringen."""
    ext, prep, cols = params["drift"]["external"], params["prepare"], params["columns"]
    raw = pd.read_csv(ROOT / ext["path"], usecols=ext["usecols"] + ext["equipment_columns"], low_memory=False)
    raw = raw[(raw["country_code"] == ext["country"]) & ~raw["is_new"]]
    equipment = [translate_equipment(row, ext["equipment"])
                 for row in raw[ext["equipment_columns"]].itertuples(index=False)]
    frame = pd.DataFrame({
        cols["make"]: raw["make"],
        cols["model"]: raw["model"],
        cols["year"]: pd.to_datetime(raw["registration_date"], errors="coerce").dt.year,
        cols["mileage"]: raw["mileage_km_raw"],
        cols["power"]: raw["power_kw"].where(raw["power_kw"] >= prep["power_kw_min"]),
        cols["fuel"]: raw["fuel_category"].map(ext["fuel"]),
        cols["transmission"]: raw["transmission"].map(ext["transmission"]),
        cols["body"]: raw["body_type"].map(ext["body"]),
        cols["equipment"]: equipment,
        cols["target"]: raw["price"],
    })
    keep = (
        frame[cols["target"]].between(prep["price_min"], prep["price_max"])
        & frame[cols["year"]].between(prep["year_min"], prep["year_max"])
        & frame[cols["mileage"]].between(prep["mileage_min"], prep["mileage_max"])
    )
    return frame[keep].reset_index(drop=True)


def load_current(args, params: dict) -> tuple[str, pd.DataFrame]:
    cfg, cols = params["drift"], params["columns"]
    if args.extern:
        return "extern", load_external(params)
    if args.log:
        frame = read_request_log(Path(args.log)).rename(columns={"asking_price_eur": cols["target"]})
        for column in cfg["numeric"] + cfg["categorical"]:  # optionale Felder können im Log fehlen
            if column not in frame:
                frame[column] = np.nan
        equipment = frame[cols["equipment"]] if cols["equipment"] in frame else pd.Series([[]] * len(frame))
        frame[cols["equipment"]] = [json.dumps(e if isinstance(e, list) else [], ensure_ascii=False) for e in equipment]
        return f"log:{args.log}", frame
    frame = pd.read_parquet(ROOT / cfg["current"])
    for column, value in cfg["scenarios"][args.szenario].items():
        frame = frame[frame[column] == value]
    return args.szenario, frame


# ---------- Ausgabe ----------

def print_report(name: str, report: dict) -> None:
    print(f"Drift-Check: Referenz Train ({report['reference_rows']} Zeilen) gegen '{name}' ({report['current_rows']} Zeilen)")
    print(f"{'Merkmal':<26}{'PSI':>8}  Status")
    for row in report["features"]:
        print(f"{row['feature']:<26}{row['psi']:>8.3f}  {row['status']}")
    if report["drift"]:
        print(f"Eingaben: DRIFT bei {len(report['drifted_features'])} von {len(report['features'])} Merkmalen "
              f"(Schwelle PSI > {report['threshold']}): {', '.join(report['drifted_features'])}")
    else:
        print(f"Eingaben: kein Drift (alle Merkmale PSI <= {report['threshold']})")
    quality = report.get("quality")
    if quality:
        print(f"Preise ({quality['rows']} Zeilen mit Preis): MAE {quality['mae']:.0f} EUR, MAPE {quality['mape']:.1f} % "
              f"(Test: {quality['reference_mape']:.1f} %), mittlere Abweichung {quality['median_error_pct']:+.1f} %")
        fair = quality.get("test_without_equipment")
        if fair:
            print(f"Zum Vergleich, Test ohne Ausstattung: MAPE {fair['mape']:.1f} %, mittlere Abweichung "
                  f"{fair['median_error_pct']:+.1f} % (aktuelle Daten haben keine Ausstattung)")
        verdict = {"DRIFT": "RESIDUAL-DRIFT", "beobachten": "beobachten, noch kein Alarm",
                   "stabil": "kein Residual-Drift"}[quality["status"]]
        print(f"Preise: {verdict} (MAPE ist das {quality['mape_ratio']:.2f}-Fache des Testfehlers, Schwelle "
              f"{quality['max_mape_ratio']}; mittlere Abweichung, Schwelle +/-{quality['max_median_error_pct']} %)")


def main(argv=None) -> int:
    params = load_params()
    cfg = params["drift"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--szenario", choices=list(cfg["scenarios"]), default="kontrolle")
    parser.add_argument("--extern", action="store_true", help="Plan-B-Datensatz aus params.yaml (drift.external)")
    parser.add_argument("--log", help="JSONL-Log des Service statt eines Szenarios")
    parser.add_argument("--out", default="reports/drift.json")
    args = parser.parse_args(argv)

    reference = pd.read_parquet(ROOT / cfg["reference"])
    name, current = load_current(args, params)
    if len(current) < cfg["min_rows"]:
        print(f"Zu wenig aktuelle Daten für '{name}': {len(current)} Zeilen, nötig sind {cfg['min_rows']}. Kein Urteil.")
        return EXIT_TOO_FEW

    report = {"current": name, **drift_report(reference, current, cfg)}
    quality = quality_check(current, params)
    if quality:
        report["quality"] = quality
    print_report(name, report)
    write_json(args.out, report)
    return EXIT_DRIFT if report["drift"] or (quality and quality["drift"]) else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
