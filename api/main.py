"""Serve predictions from the trained churn artifact."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal, Self

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from src.predict import DEFAULT_MODEL, load_model, predict
from src.preprocessing import FEATURES
from src.schema import (
    CATEGORY_VALUES, INTERNET_ADDONS, ContractType, Gender, InternetAddon,
    InternetPlan, PaymentType, PhoneLines, YesNo,
)

MAX_TENURE_MONTHS = 1200
MAX_CHARGE = 1_000_000
SENIOR_VALUES = CATEGORY_VALUES["SeniorCitizen"]
Charge = Annotated[float, Field(ge=0, le=MAX_CHARGE)]


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    tenure: Annotated[int, Field(ge=0, le=MAX_TENURE_MONTHS)]
    MonthlyCharges: Charge
    TotalCharges: Charge | None
    gender: Gender
    SeniorCitizen: Annotated[int, Field(ge=min(SENIOR_VALUES), le=max(SENIOR_VALUES))]
    Partner: YesNo
    Dependents: YesNo
    PhoneService: YesNo
    MultipleLines: PhoneLines
    InternetService: InternetPlan
    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon
    Contract: ContractType
    PaperlessBilling: YesNo
    PaymentMethod: PaymentType

    @field_validator("tenure", "MonthlyCharges", "TotalCharges", mode="before")
    @classmethod
    def check_numeric_range(cls, value: object, info: ValidationInfo) -> object:
        limit = MAX_TENURE_MONTHS if info.field_name == "tenure" else MAX_CHARGE
        # Compare Python integers before any conversion to a floating-point value.
        if type(value) in (int, float) and not 0 <= value <= limit:
            raise ValueError(f"{info.field_name} must be finite and between 0 and {limit}.")
        return value

    @model_validator(mode="after")
    def check_service_consistency(self) -> Self:
        errors = []
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            errors.append("MultipleLines must be 'No phone service' exactly when PhoneService is 'No'.")

        no_internet = self.InternetService == "No"
        inconsistent_addons = [
            field for field in INTERNET_ADDONS
            if (getattr(self, field) == "No internet service") != no_internet
        ]
        if inconsistent_addons:
            expected = "'No internet service'" if no_internet else "'Yes' or 'No'"
            errors.append(
                f"{', '.join(inconsistent_addons)} must be {expected} "
                f"when InternetService is '{self.InternetService}'."
            )
        if errors:
            raise ValueError(" ".join(errors))
        return self


class ChurnPrediction(BaseModel):
    predicted_class: Literal["No", "Yes"]
    churn_probability: Annotated[float, Field(ge=0, le=1)]
    classification_threshold: Annotated[float, Field(ge=0, le=1)]


@asynccontextmanager
async def lifespan(app):
    path = Path(os.environ.get("CHURN_MODEL_PATH", str(DEFAULT_MODEL)))
    app.state.model = load_model(path)
    yield


app = FastAPI(title="Telco Churn Prediction", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exception: RequestValidationError):
    # Rejected values can include NaN or infinity, which JSON cannot represent.
    detail = [
        {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
        for error in exception.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model": request.app.state.model["model_name"]}


@app.post("/predict", response_model=ChurnPrediction)
def predict_customer(customer: CustomerFeatures, request: Request):
    artifact = request.app.state.model
    features = pd.DataFrame([customer.model_dump()], columns=FEATURES)
    labels, probabilities = predict(artifact, features)
    return ChurnPrediction(
        predicted_class="Yes" if labels[0] == 1 else "No",
        churn_probability=float(probabilities[0]),
        classification_threshold=artifact["threshold"],
    )
