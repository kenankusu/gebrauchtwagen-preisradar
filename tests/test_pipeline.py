import json

import numpy as np
import pandas as pd
import pytest

from common import load_params, metrics
from dedup import dedup
from features import fit_features, transform
from prepare import clean_equipment, normalize_fuel, prepare
from split import split
from train_baseline import fit_baseline, predict_baseline

PARAMS = load_params()
COLS = PARAMS["columns"]
SELLER = COLS["seller"] + COLS["identifiers"]


def raw_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "id": [f"x{i}" for i in range(n)],
        "make": rng.choice(["BMW", "SEAT"], n),
        "model": rng.choice(["320", "Ibiza"], n),
        "version": "Anruf 0151 …",
        "price_eur": rng.choice([100.0, 500.0, 9000.0, 200000.0, 300000.0], n),
        "mileage_km": rng.integers(0, 600000, n),
        "first_registration_year": rng.choice([1990, 1996, 2015, 2026, 2030], n),
        "power_kw": rng.choice([0.0, 100.0], n),
        "fuel_type": rng.choice(["b", "Diesel", None], n),
        "transmission": rng.choice(["Automatik", ""], n),
        "body_type": rng.choice(["Van", None], n),
        "seller_country": rng.choice(["DE", "IT"], n),
        "seller_name": "Max", "seller_zip": rng.choice(["49377", ""], n), "seller_city": "Vechta",
        "main_image_url": "http://x",
        "price_evaluation": "Guter Preis",
        "equipment": rng.choice(['["ABS", "Navi"]', '{"Komfort": ["Antiblockiersystem"]}', "kaputt"], n),
    })


def test_prepare_filters_country_and_bounds():
    out, counts = prepare(raw_frame(), PARAMS)
    cfg = PARAMS["prepare"]
    assert len(out) and (out.seller_country == "DE").all()
    assert out.price_eur.between(cfg["price_min"], cfg["price_max"]).all()
    assert out.first_registration_year.between(cfg["year_min"], cfg["year_max"]).all()
    assert out.mileage_km.between(0, cfg["mileage_max"]).all()
    assert "SEAT" not in set(out.make)
    assert counts["raw"] > counts["after_country_filter"] > counts["after_plausibility"] == len(out)
    items = {i for v in out.equipment for i in json.loads(v)}
    assert items and not items & set(cfg["equipment_synonyms"])


def test_equipment_and_fuel_cleaning():
    cfg = PARAMS["prepare"]
    assert clean_equipment('{"a": ["Antiblockiersystem"], "b": ["ABS"]}', cfg) == '["ABS"]'
    assert clean_equipment('["Kilometerstand", "Autohaus X GmbH"]', cfg) == "[]"
    assert clean_equipment(None, cfg) == clean_equipment("{kaputt", cfg) == "[]"
    cases = {"b": "Benzin", "2": "Hybrid Benzin", "Elektro/Diesel": "Hybrid Diesel", "Strom": "Elektro",
             "Hybrid (Benzin/Elektro), Plug-in-Hybrid": "Plug-in-Hybrid", "Autogas (LPG)": "LPG"}
    assert {k: normalize_fuel(k, cfg["fuel_rules"]) for k in cases} == cases


def test_dedup_unique_keys_and_no_seller_columns():
    df = prepare(raw_frame(), PARAMS)[0]
    twin = df.iloc[[0]].assign(price_eur=12345.0)  # gleicher Wagen, anderer Preis
    df = pd.concat([df, df.iloc[:20], twin], ignore_index=True)
    df.loc[df.index[-3:], "model"] = np.nan  # fehlendes Modell darf group_id nicht brechen
    out, report = dedup(df, PARAMS)
    assert report["removed"] >= 20
    assert not set(SELLER) & set(out.columns)
    assert len(out) == len(df.drop_duplicates(PARAMS["dedup"]["exact_key"]))
    assert out.group_id.str.len().eq(PARAMS["dedup"]["hash_len"]).all()
    # Preis-Zwilling bleibt erhalten, teilt aber die group_id
    both, _ = dedup(pd.concat([df.iloc[[0]], twin]), PARAMS)
    assert len(both) == 2 and both.group_id.nunique() == 1


def test_split_disjoint_grouped_and_shares():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"row": range(20000), "group_id": rng.integers(0, 15000, 20000).astype(str)})
    parts = split(df, PARAMS["split"], PARAMS["seed"])
    rows = [set(p.row) for p in parts.values()]
    groups = [set(p.group_id) for p in parts.values()]
    for i in range(3):
        for j in range(i + 1, 3):
            assert not rows[i] & rows[j]
            assert not groups[i] & groups[j]
    assert set().union(*rows) == set(df.row)
    for name, part in parts.items():
        assert len(part) / len(df) == pytest.approx(PARAMS["split"][name], abs=0.01)


def test_features_contain_no_leakage_or_seller_columns():
    df = prepare(raw_frame(), PARAMS)[0].assign(group_id="g")
    spec = fit_features(df, PARAMS)
    # absichtlich mit Verkäuferspalten im Input (wie im Leak-Check)
    out, feature_list = transform(df, spec, PARAMS)
    forbidden = {"price_eur", "price_evaluation", *SELLER}
    assert not forbidden & set(feature_list)
    assert not set(SELLER) & set(out.columns)
    assert (out.km_per_year <= out.mileage_km).all()
    unseen, _ = transform(df.assign(make="Trabant"), spec, PARAMS)
    assert unseen.make.isna().all()


def test_baseline_fallback_chain():
    train = pd.DataFrame({
        "make": ["BMW", "BMW", "Fiat"], "model": ["320", "X1", "500"],
        "first_registration_year": [2020, 2020, 2018], "price_eur": [20000.0, 30000.0, 7000.0],
    })
    query = pd.DataFrame({
        "make": pd.Categorical(["BMW", "BMW", "BMW", None]),
        "model": pd.Categorical(["320", "320", "unbekannt", None]),
        "first_registration_year": [2020, 2001, 2020, 2020],
    })
    pred = predict_baseline(fit_baseline(train, COLS), query, COLS)
    assert pred.tolist() == pytest.approx([20000, 20000, 25000, 19000])


def test_metrics():
    assert metrics([100, 200], [110, 160]) == {"mae": 25.0, "mape": 15.0, "medae": 25.0}
