"""Drift-Check: Sehen die aktuellen Eingaben noch so aus wie die Trainingsdaten?

Je Merkmal wird der PSI (Population Stability Index) zwischen Referenz (Train) und
aktuellen Daten berechnet. Liegt ein Merkmal über der Schwelle aus params.yaml,
meldet das Skript Drift und endet mit Exit-Code 1.

Aufruf:
    uv run python src/drift_check.py                       # Kontrolle: Train gegen Test
    uv run python src/drift_check.py --szenario elektro    # simulierte Marktverschiebung
    uv run python src/drift_check.py --log logs/requests.jsonl   # Anfragen an den Service
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, load_params, write_json

MISSING = "fehlt"
OTHER = "Sonstige"
EPS = 1e-4  # Untergrenze für Anteile, damit ln(0) nicht vorkommt

EXIT_OK, EXIT_DRIFT, EXIT_TOO_FEW = 0, 1, 2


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


def read_request_log(path: Path) -> pd.DataFrame:
    """Erfolgreiche /estimate-Anfragen aus dem JSONL-Log des Service als Tabelle."""
    inputs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("path") == "/estimate" and entry.get("status_code") == 200 and isinstance(entry.get("input"), dict):
            inputs.append(entry["input"])
    return pd.DataFrame(inputs)


def load_current(args, cfg: dict) -> tuple[str, pd.DataFrame]:
    if args.log:
        frame = read_request_log(Path(args.log))
        for column in cfg["numeric"] + cfg["categorical"]:  # optionale Felder können im Log fehlen
            if column not in frame:
                frame[column] = np.nan
        return f"log:{args.log}", frame
    frame = pd.read_parquet(ROOT / cfg["current"])
    for column, value in cfg["scenarios"][args.szenario].items():
        frame = frame[frame[column] == value]
    return args.szenario, frame


def print_report(name: str, report: dict) -> None:
    print(f"Drift-Check: Referenz Train ({report['reference_rows']} Zeilen) gegen '{name}' ({report['current_rows']} Zeilen)")
    print(f"{'Merkmal':<26}{'PSI':>8}  Status")
    for row in report["features"]:
        print(f"{row['feature']:<26}{row['psi']:>8.3f}  {row['status']}")
    if report["drift"]:
        print(f"Ergebnis: DRIFT bei {len(report['drifted_features'])} von {len(report['features'])} Merkmalen "
              f"(Schwelle PSI > {report['threshold']}): {', '.join(report['drifted_features'])}")
    else:
        print(f"Ergebnis: kein Drift (alle Merkmale PSI <= {report['threshold']})")


def main(argv=None) -> int:
    cfg = load_params()["drift"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--szenario", choices=list(cfg["scenarios"]), default="kontrolle")
    parser.add_argument("--log", help="JSONL-Log des Service statt eines Szenarios")
    parser.add_argument("--out", default="reports/drift.json")
    args = parser.parse_args(argv)

    reference = pd.read_parquet(ROOT / cfg["reference"])
    name, current = load_current(args, cfg)
    if len(current) < cfg["min_rows"]:
        print(f"Zu wenig aktuelle Daten für '{name}': {len(current)} Zeilen, nötig sind {cfg['min_rows']}. Kein Urteil.")
        return EXIT_TOO_FEW

    report = {"current": name, **drift_report(reference, current, cfg)}
    print_report(name, report)
    write_json(args.out, report)
    return EXIT_DRIFT if report["drift"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
