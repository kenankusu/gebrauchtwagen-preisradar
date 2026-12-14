import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from service import ModelRuntime, create_app
from common import load_params
from train_lgbm import fit_quantile_models


class FakeBooster:
    def predict(self, data, *, pred_contrib=False):
        values = np.zeros((len(data), data.shape[1] + 1))
        values[:, 0] = 0.1
        values[:, 1] = -0.05
        return values


class FakeModel:
    booster_ = FakeBooster()

    def __init__(self, prediction=10_000.0):
        self.prediction = prediction

    def predict(self, data):
        assert pd.api.types.is_numeric_dtype(data["power_kw"])
        return np.full(len(data), np.log(self.prediction))


@pytest.fixture
def client(tmp_path, monkeypatch):
    params = load_params()
    monkeypatch.setenv("PRICE_RADAR_LOG", str(tmp_path / "requests.jsonl"))
    features = [
        "make", "model", "fuel_type", "transmission", "body_type",
        "first_registration_year", "vehicle_age", "mileage_km", "km_per_year",
        "power_kw", "equipment_known", "eq_ABS",
    ]
    runtime = ModelRuntime(
        model=FakeModel(),
        lower_quantile_model=FakeModel(9_000.0),
        upper_quantile_model=FakeModel(11_000.0),
        features=features,
        spec={
            "equipment": ["ABS"],
            "categories": {
                "make": ["BMW"],
                "model": ["320"],
                "fuel_type": ["Benzin"],
                "transmission": ["Automatik"],
                "body_type": ["Limousine"],
            },
            "models_by_make": {"BMW": ["320"]},
        },
        params=params,
        interval_coverage=0.8,
    )
    app = create_app(root=tmp_path, runtime_loader=lambda _: runtime)
    with TestClient(app) as test_client:
        yield test_client


def valid_request(**overrides):
    return {
        "make": "BMW",
        "model": "320",
        "first_registration_year": 2020,
        "mileage_km": 50_000,
        "power_kw": 135,
        "fuel_type": "Benzin",
        "transmission": "Automatik",
        "body_type": "Limousine",
        "equipment": ["ABS"],
        "asking_price_eur": 12_000,
        **overrides,
    }


def test_options_are_built_from_training_spec(client):
    response = client.get("/options")

    assert response.status_code == 200
    assert response.json()["makes"] == ["BMW"]
    assert response.json()["models_by_make"] == {"BMW": ["320"]}


def test_estimate_returns_range_valuation_and_shap_explanation(client):
    response = client.post("/estimate", json=valid_request())

    assert response.status_code == 200
    result = response.json()
    assert result["estimated_price_eur"] == 10_000.0
    assert result["price_range"] == {
        "lower_eur": 9_000.0,
        "upper_eur": 11_000.0,
        "coverage_percent": 80.0,
    }
    assert result["valuation"]["status"] == "überbewertet"
    assert result["valuation"]["asking_vs_estimate_pct"] == 20.0
    assert result["explanation"][0] == {
        "feature": "Marke",
        "direction": "erhöht",
        "contribution_log_price": 0.1,
    }


def test_crossed_quantile_predictions_are_sorted_and_reported(client):
    runtime = client.app.state.runtime
    runtime.lower_quantile_model.prediction = 12_000.0
    runtime.upper_quantile_model.prediction = 11_000.0

    response = client.post("/estimate", json=valid_request())

    assert response.status_code == 200
    result = response.json()
    assert result["price_range"]["lower_eur"] == 11_000.0
    assert result["price_range"]["upper_eur"] == 12_000.0
    assert any("gekreuzte Grenzen" in warning for warning in result["warnings"])


def test_estimate_rejects_out_of_range_and_unknown_categories(client):
    invalid_year = client.post(
        "/estimate", json=valid_request(first_registration_year=1990))
    unknown_model = client.post("/estimate", json=valid_request(model="X5"))

    assert invalid_year.status_code == 422
    assert unknown_model.status_code == 422


def test_offer_price_is_optional(client):
    request = valid_request()
    request.pop("asking_price_eur")

    response = client.post("/estimate", json=request)

    assert response.status_code == 200
    assert response.json()["valuation"] is None


def test_missing_power_is_transformed_as_numeric_missing_value(client):
    response = client.post("/estimate", json=valid_request(power_kw=None))

    assert response.status_code == 200


def test_homepage_serves_the_static_estimation_form(client):
    response = client.get("/")

    assert response.status_code == 200
    assert 'id="estimate-form"' in response.text
    assert 'fetch("/estimate"' in response.text


def test_optional_selects_are_submitted_with_form_data(client):
    html = client.get("/").text

    for field in ("fuel_type", "transmission", "body_type"):
        assert f'<select id="{field}" name="{field}">' in html


def test_requests_are_logged_with_inputs_and_status(client, tmp_path):
    response = client.post("/estimate", json=valid_request())
    invalid = client.post(
        "/estimate", json=valid_request(first_registration_year=1990))

    assert response.status_code == 200
    assert invalid.status_code == 422
    lines = (tmp_path / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    success_entry, invalid_entry = map(json.loads, lines)
    entry = success_entry
    assert entry["path"] == "/estimate"
    assert entry["status_code"] == 200
    assert entry["input"]["asking_price_eur"] == 12_000
    assert entry["duration_ms"] >= 0
    assert invalid_entry["status_code"] == 422


def test_unmodeled_optional_categories_are_reported_but_accepted(client):
    response = client.post(
        "/estimate",
        json=valid_request(fuel_type="LPG", equipment=["Alarmanlage"]),
    )

    assert response.status_code == 200
    assert any("fuel_type" in warning for warning in response.json()["warnings"])
    assert any("Alarmanlage" in warning for warning in response.json()["warnings"])


def test_equipment_synonyms_are_normalized_before_feature_transform(client):
    response = client.post(
        "/estimate",
        json=valid_request(equipment=["Antiblockiersystem"]),
    )

    assert response.status_code == 200
    assert response.json()["warnings"] == []


def test_quantile_models_reject_invalid_quantile_order():
    params = load_params()
    params["api"]["lower_quantile"] = 0.9

    with pytest.raises(ValueError, match="quantiles"):
        fit_quantile_models({}, [], params)
