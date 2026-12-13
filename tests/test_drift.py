import json

import numpy as np
import pandas as pd

from common import load_params
from drift_check import drift_report, psi, read_request_log, shares

CFG = load_params()["drift"]


def frame(n, seed, mileage_mean=90000, electric_share=0.05):
    """Künstliche Inserate; mileage_mean und electric_share verschieben die Verteilung."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "mileage_km": rng.normal(mileage_mean, 30000, n).clip(0),
        "first_registration_year": rng.integers(2005, 2027, n),
        "power_kw": rng.normal(110, 30, n).clip(10),
        "make": rng.choice(["BMW", "Seat", "Audi"], n),
        "fuel_type": rng.choice(["Elektro", "Benzin"], n, p=[electric_share, 1 - electric_share]),
        "transmission": rng.choice(["Automatik", "Schaltgetriebe"], n),
        "body_type": rng.choice(["Limousine", None], n),
    })


def test_psi_identical_distribution_is_zero():
    s = shares(pd.Series(["a", "a", "b", "c"]))
    assert psi(s, s) == 0.0


def test_same_distribution_no_alarm():
    report = drift_report(frame(20000, seed=1), frame(5000, seed=2), CFG)
    assert report["drift"] is False
    assert all(row["psi"] < CFG["warn"] for row in report["features"])


def test_shifted_distribution_raises_alarm():
    shifted = frame(5000, seed=2, mileage_mean=160000, electric_share=0.9)
    report = drift_report(frame(20000, seed=1), shifted, CFG)
    assert report["drift"] is True
    assert {"mileage_km", "fuel_type"} <= set(report["drifted_features"])
    assert "make" not in report["drifted_features"]  # unveränderte Merkmale bleiben ruhig


def test_new_category_and_missing_values_count_as_drift():
    reference, current = frame(5000, seed=1), frame(5000, seed=2)
    current["make"] = "Tesla"          # im Training unbekannt -> "Sonstige"
    current["power_kw"] = np.nan       # Feld fällt aus -> eigene Klasse "fehlt"
    report = drift_report(reference, current, CFG)
    assert {"make", "power_kw"} <= set(report["drifted_features"])


def test_request_log_keeps_only_successful_estimates(tmp_path):
    ok = {"make": "BMW", "model": "320", "first_registration_year": 2018, "mileage_km": 80000}
    lines = [
        {"path": "/estimate", "status_code": 200, "input": ok},
        {"path": "/estimate", "status_code": 422, "input": {"make": ""}},
        {"path": "/health", "status_code": 200, "input": None},
    ]
    log = tmp_path / "requests.jsonl"
    log.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    logged = read_request_log(log)
    assert len(logged) == 1 and logged.loc[0, "make"] == "BMW"
