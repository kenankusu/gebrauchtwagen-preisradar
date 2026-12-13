import json

import numpy as np
import pandas as pd

from common import load_params
from drift_check import drift_report, load_external, psi, read_request_log, residual_report, shares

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


def prices(n=2000, seed=0):
    return np.random.default_rng(seed).uniform(5000, 60000, n)


def test_residuals_like_test_error_no_alarm():
    y = prices()
    noise = np.random.default_rng(1).normal(1.0, 0.15, len(y))
    report = residual_report(y, y * noise, reference_mape=12.0, max_ratio=1.5, max_bias_pct=10)
    assert report["drift"] is False and report["reasons"] == []


def test_systematic_underestimate_raises_alarm():
    y = prices()
    report = residual_report(y, y * 0.85, reference_mape=15.0, max_ratio=1.5, max_bias_pct=10)
    assert report["drift"] is True and report["reasons"] == ["bias"]
    assert report["median_error_pct"] > 10  # Modell schätzt zu niedrig -> positives Vorzeichen


def test_larger_scatter_raises_alarm():
    y = prices()
    noise = np.random.default_rng(1).normal(1.0, 0.45, len(y))
    report = residual_report(y, y * noise, reference_mape=12.0, max_ratio=1.5, max_bias_pct=10)
    assert "mape" in report["reasons"]


def test_external_data_is_mapped_and_filtered(tmp_path):
    rows = pd.DataFrame({
        "price": [20000, 30000, 25000, 999999],
        "make": ["BMW"] * 4, "model": ["320"] * 4,
        "mileage_km_raw": [50000, 10, 70000, 1000],
        "registration_date": ["2020-05-01", "2025-01-01", "2019-03-01", "2024-01-01"],
        "body_type": ["Sedan", "Coupe", "Sedan", "Sedan"],
        "power_kw": [135.0, 135.0, 5.0, 135.0],
        "transmission": ["Automatic", "Manual", "Automatic", "Automatic"],
        "fuel_category": ["Gasoline", "Electric", "Diesel", "Diesel"],
        "is_new": [False, True, False, False],
        "country_code": ["DE", "DE", "DE", "DE"],
        "equipment_comfort": ["['Seat heating', 'Massage seats']", "[]", "[]", "[]"],
        "equipment_entertainment": ["['Digital radio']", "[]", "kaputt", "[]"],
        "equipment_extra": ["['Alloy wheels (19\")']", "[]", "[]", "[]"],
        "equipment_safety": ["['ABS']", "[]", None, "[]"],
    })
    path = tmp_path / "plan_b.csv"
    rows.to_csv(path, index=False)
    params = load_params()
    params["drift"]["external"]["path"] = str(path)
    out = load_external(params)
    assert len(out) == 2                                   # Neuwagen und Preis über der Grenze fallen raus
    assert out.loc[0, "fuel_type"] == "Benzin" and out.loc[0, "transmission"] == "Automatik"
    assert out.loc[0, "body_type"] == "Limousine" and out.loc[0, "first_registration_year"] == 2020
    assert pd.isna(out.loc[1, "power_kw"])                 # 5 kW gilt wie im Training als fehlend
    # englische Namen werden übersetzt, Unbekanntes ("Massage seats") fällt weg, Felgengröße wird abgeschnitten
    assert json.loads(out.loc[0, "equipment"]) == ["ABS", "Leichtmetallfelgen", "Radio DAB", "Sitzheizung"]
    assert out.loc[1, "equipment"] == "[]"                 # kaputte oder leere Angaben -> keine Ausstattung


def test_moderate_bias_is_watch_not_alarm():
    y = prices()
    report = residual_report(y, y * 0.93, reference_mape=15.0, max_ratio=1.5, max_bias_pct=10, warn_bias_pct=5)
    assert report["drift"] is False and report["status"] == "beobachten"
