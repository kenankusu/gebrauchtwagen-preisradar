"""FastAPI service for the trained used-car price model."""
import json
import logging
import math
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Protocol

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
import yaml

from common import ROOT
from features import transform
from prepare import clean_equipment, fix_text, normalize_fuel

PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
PREPARE = PARAMS["prepare"]


class Booster(Protocol):
    def predict(self, data: pd.DataFrame, *, pred_contrib: bool = False) -> np.ndarray: ...


class Regressor(Protocol):
    booster_: Booster

    def predict(self, data: pd.DataFrame) -> np.ndarray: ...


class EstimateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    make: str = Field(min_length=1)
    model: str = Field(min_length=1)
    first_registration_year: int = Field(
        ge=PREPARE["year_min"], le=PREPARE["year_max"])
    mileage_km: int = Field(
        ge=PREPARE["mileage_min"], le=PREPARE["mileage_max"])
    power_kw: float | None = Field(
        default=None, ge=PREPARE["power_kw_min"], allow_inf_nan=False)
    fuel_type: str | None = None
    transmission: str | None = None
    body_type: str | None = None
    equipment: list[str] = Field(default_factory=list)
    asking_price_eur: float | None = Field(
        default=None,
        ge=PREPARE["price_min"],
        le=PREPARE["price_max"],
        allow_inf_nan=False,
    )

    @field_validator("make", "model")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        return value

    @field_validator("fuel_type", "transmission", "body_type")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None

    @field_validator("equipment")
    @classmethod
    def strip_equipment(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values]
        if any(not item for item in cleaned):
            raise ValueError("equipment entries must not be empty")
        return cleaned


class PriceRange(BaseModel):
    lower_eur: float
    upper_eur: float
    coverage_percent: float


class Valuation(BaseModel):
    asking_price_eur: float
    difference_eur: float
    asking_vs_estimate_pct: float
    status: Literal["unterbewertet", "im_preisband", "überbewertet"]


class ExplanationItem(BaseModel):
    feature: str
    direction: Literal["erhöht", "senkt"]
    contribution_log_price: float


class EstimateResponse(BaseModel):
    estimated_price_eur: float
    price_range: PriceRange
    valuation: Valuation | None
    explanation: list[ExplanationItem]
    warnings: list[str] = Field(default_factory=list)


class OptionsResponse(BaseModel):
    makes: list[str]
    models_by_make: dict[str, list[str]]
    fuel_types: list[str]
    transmissions: list[str]
    body_types: list[str]
    equipment: list[str]


@dataclass(frozen=True)
class ModelRuntime:
    model: Regressor
    lower_quantile_model: Regressor
    upper_quantile_model: Regressor
    features: list[str]
    spec: dict
    params: dict
    interval_coverage: float


def load_runtime(root: Path = ROOT) -> ModelRuntime:
    """Load required training artifacts; missing or incompatible files fail startup."""
    model = joblib.load(root / "models/lgbm.joblib")
    if not isinstance(model, lgb.LGBMRegressor) or not hasattr(model, "booster_"):
        raise TypeError("models/lgbm.joblib is not a fitted LightGBM regressor")

    features = json.loads((root / "data/features/features.json").read_text(encoding="utf-8"))
    spec = json.loads((root / "data/features/spec.json").read_text(encoding="utf-8"))
    quantile_models = joblib.load(root / "models/lgbm_quantiles.joblib")
    params = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))

    if not isinstance(features, list) or not features or len(features) != len(set(features)):
        raise ValueError("data/features/features.json must contain unique feature names")
    lightgbm_features = [name.replace(" ", "_") for name in features]
    if not isinstance(quantile_models, dict) or set(quantile_models) != {"lower", "upper"}:
        raise ValueError("models/lgbm_quantiles.joblib must contain lower and upper models")
    for model_name, candidate in (
        ("point", model),
        ("lower quantile", quantile_models["lower"]),
        ("upper quantile", quantile_models["upper"]),
    ):
        if not isinstance(candidate, lgb.LGBMRegressor) or not hasattr(candidate, "booster_"):
            raise TypeError(f"{model_name} artifact is not a fitted LightGBM regressor")
        if candidate.booster_.feature_name() != lightgbm_features:
            raise ValueError(f"{model_name} model feature names do not match the feature manifest")
    if not isinstance(spec.get("models_by_make"), dict):
        raise ValueError("feature spec is missing models_by_make; rerun the DVC pipeline")

    lower_quantile = float(params["api"]["lower_quantile"])
    upper_quantile = float(params["api"]["upper_quantile"])
    if not 0 < lower_quantile < upper_quantile < 1:
        raise ValueError("params.yaml must define quantiles satisfying 0 < lower < upper < 1")

    return ModelRuntime(
        model=model,
        lower_quantile_model=quantile_models["lower"],
        upper_quantile_model=quantile_models["upper"],
        features=features,
        spec=spec,
        params=params,
        interval_coverage=upper_quantile - lower_quantile,
    )


def feature_label(name: str) -> str:
    labels = {
        "make": "Marke",
        "model": "Modell",
        "fuel_type": "Kraftstoff",
        "transmission": "Getriebe",
        "body_type": "Karosserie",
        "first_registration_year": "Erstzulassungsjahr",
        "vehicle_age": "Fahrzeugalter",
        "mileage_km": "Kilometerstand",
        "km_per_year": "Kilometer pro Jahr",
        "power_kw": "Leistung",
        "equipment_known": "Ausstattungsangabe",
    }
    if name.startswith("eq_"):
        return f"Ausstattung: {name.removeprefix('eq_')}"
    return labels.get(name, name)


def create_app(
    root: Path = ROOT,
    runtime_loader: Callable[[Path], ModelRuntime] = load_runtime,
) -> FastAPI:
    request_logger = logging.getLogger(f"preisradar.requests.{id(root)}.{id(runtime_loader)}")
    request_logger.setLevel(logging.INFO)
    request_logger.propagate = False

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = runtime_loader(root)
        configured_path = Path(
            os.getenv("PRICE_RADAR_LOG", str(root / "logs" / "requests.jsonl"))
        ).expanduser()
        log_path = configured_path if configured_path.is_absolute() else root / configured_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        request_logger.addHandler(handler)
        try:
            yield
        finally:
            request_logger.removeHandler(handler)
            handler.close()

    app = FastAPI(
        title="Gebrauchtwagen-Preisradar",
        description="Schätzt den Marktpreis deutscher Gebrauchtwagen-Inserate.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        started = time.perf_counter()
        status_code = 500
        payload = None
        if request.url.path == "/estimate" and request.method in {"POST", "PUT", "PATCH"}:
            try:
                parsed_payload = json.loads(await request.body())
                payload = (
                    parsed_payload
                    if isinstance(parsed_payload, dict)
                    else {"invalid_payload": True}
                )
            except (UnicodeDecodeError, json.JSONDecodeError):
                payload = {"invalid_json": True}
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            request_logger.info(json.dumps({
                "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                "input": payload,
            }, ensure_ascii=False, allow_nan=False))

    def runtime_for(request: Request) -> ModelRuntime:
        runtime = getattr(request.app.state, "runtime", None)
        if runtime is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        return runtime

    @app.get("/health", tags=["service"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        page = (Path(__file__).with_name("index.html")).read_text(encoding="utf-8")
        return HTMLResponse(page)

    @app.get("/options", response_model=OptionsResponse, tags=["service"])
    def options(request: Request) -> OptionsResponse:
        runtime = runtime_for(request)
        categories = runtime.spec["categories"]
        models_by_make = runtime.spec["models_by_make"]
        return OptionsResponse(
            makes=sorted(models_by_make),
            models_by_make=models_by_make,
            fuel_types=categories["fuel_type"],
            transmissions=categories["transmission"],
            body_types=categories["body_type"],
            equipment=runtime.spec["equipment"],
        )

    @app.post("/estimate", response_model=EstimateResponse, tags=["price estimate"])
    def estimate(body: EstimateRequest, request: Request) -> EstimateResponse:
        runtime = runtime_for(request)
        spec = runtime.spec
        prepare_cfg = runtime.params["prepare"]
        normalized_make = fix_text(body.make)
        make = prepare_cfg["make_aliases"].get(normalized_make, normalized_make)
        model = fix_text(body.model)
        fuel = (
            normalize_fuel(fix_text(body.fuel_type), prepare_cfg["fuel_rules"])
            if body.fuel_type else None
        )
        transmission = fix_text(body.transmission) if body.transmission else None
        body_type = fix_text(body.body_type) if body.body_type else None
        equipment = json.loads(
            clean_equipment(json.dumps(body.equipment, ensure_ascii=False), prepare_cfg)
        )

        if make not in spec["models_by_make"]:
            raise HTTPException(status_code=422, detail=f"Unknown make: {body.make}")
        if model not in spec["models_by_make"][make]:
            raise HTTPException(
                status_code=422,
                detail=f"Model {body.model!r} is not available for make {body.make!r}",
            )
        warnings = []
        for field, value in (
            ("fuel_type", fuel),
            ("transmission", transmission),
            ("body_type", body_type),
        ):
            if value is not None and value not in spec["categories"][field]:
                warnings.append(
                    f"Unbekannter Wert für {field}: {value}; wird vom Modell als fehlend behandelt.")
        unknown_equipment = set(equipment) - set(spec["equipment"])
        if unknown_equipment:
            names = ", ".join(sorted(unknown_equipment))
            warnings.append(
                f"Nicht in den Top-Ausstattungsmerkmalen des Modells: {names}")

        columns = runtime.params["columns"]
        row = pd.DataFrame([{
            columns["make"]: make,
            columns["model"]: model,
            columns["year"]: body.first_registration_year,
            columns["mileage"]: body.mileage_km,
            columns["power"]: body.power_kw if body.power_kw is not None else np.nan,
            columns["fuel"]: fuel,
            columns["transmission"]: transmission,
            columns["body"]: body_type,
            columns["equipment"]: json.dumps(equipment, ensure_ascii=False),
        }])
        transformed, generated_features = transform(row, spec, runtime.params)
        if generated_features != runtime.features:
            raise RuntimeError("Loaded model and feature specification do not match")
        x = transformed[runtime.features]

        prediction = float(runtime.model.predict(x)[0])
        lower_prediction = float(runtime.lower_quantile_model.predict(x)[0])
        upper_prediction = float(runtime.upper_quantile_model.predict(x)[0])
        if runtime.params["train"]["target_log"]:
            try:
                prediction = math.exp(prediction)
                lower_prediction = math.exp(lower_prediction)
                upper_prediction = math.exp(upper_prediction)
            except OverflowError as exc:
                raise RuntimeError("The model returned an overflowing log-price prediction") from exc
        if not math.isfinite(prediction) or prediction <= 0:
            raise RuntimeError("The model returned an invalid price estimate")
        if not math.isfinite(lower_prediction) or not math.isfinite(upper_prediction):
            raise RuntimeError("The quantile models returned invalid price bounds")
        if lower_prediction > upper_prediction:
            lower_prediction, upper_prediction = upper_prediction, lower_prediction
            warnings.append("Die Quantilmodelle lieferten gekreuzte Grenzen; die Werte wurden sortiert.")
        lower_bound = max(0.0, lower_prediction)
        upper_bound = upper_prediction
        if upper_bound <= 0:
            raise RuntimeError("The upper quantile model returned a non-positive price bound")

        contributions = np.asarray(
            runtime.model.booster_.predict(x, pred_contrib=True), dtype=float)
        if contributions.shape != (1, len(runtime.features) + 1):
            raise RuntimeError("LightGBM returned an unexpected SHAP contribution shape")
        top_n = runtime.params["api"]["explanation_top_n"]
        ranked = sorted(
            zip(runtime.features, contributions[0, :-1], strict=True),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )[:top_n]
        explanation = [
            ExplanationItem(
                feature=feature_label(name),
                direction="erhöht" if value >= 0 else "senkt",
                contribution_log_price=round(float(value), 4),
            )
            for name, value in ranked
        ]

        price_range = PriceRange(
            lower_eur=round(lower_bound, 2),
            upper_eur=round(upper_bound, 2),
            coverage_percent=round(runtime.interval_coverage * 100, 1),
        )
        valuation = None
        if body.asking_price_eur is not None:
            difference = body.asking_price_eur - prediction
            if body.asking_price_eur < lower_bound:
                status = "unterbewertet"
            elif body.asking_price_eur > upper_bound:
                status = "überbewertet"
            else:
                status = "im_preisband"
            valuation = Valuation(
                asking_price_eur=round(body.asking_price_eur, 2),
                difference_eur=round(difference, 2),
                asking_vs_estimate_pct=round(difference / prediction * 100, 2),
                status=status,
            )

        return EstimateResponse(
            estimated_price_eur=round(prediction, 2),
            price_range=price_range,
            valuation=valuation,
            explanation=explanation,
            warnings=warnings,
        )

    return app


app = create_app()
