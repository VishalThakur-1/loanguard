"""FastAPI service: POST /predict returns default probability + SHAP reasons."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.predict import Scorer

STATIC = Path(__file__).parent / "static"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["scorer"] = Scorer()          # load model once at startup, not per request
    except FileNotFoundError as e:
        state["error"] = str(e)
    yield
    state.clear()


app = FastAPI(title="LoanGuard", version="1.0.0",
              description="Loan default risk scoring with SHAP explanations.",
              lifespan=lifespan)


class Applicant(BaseModel):
    utilization: float = Field(..., ge=0, le=10, description="Balance / credit limit on unsecured lines (0.3 = 30%)")
    age: int = Field(..., ge=18, le=110)
    late_30_59: int = Field(0, ge=0, le=98, description="Times 30-59 days past due in last 2 years")
    debt_ratio: float = Field(..., ge=0, description="Monthly debt payments / monthly income")
    monthly_income: Optional[float] = Field(None, ge=0, description="Leave empty if unknown")
    open_credit_lines: int = Field(..., ge=0, le=100)
    late_90: int = Field(0, ge=0, le=98, description="Times 90+ days late")
    real_estate_loans: int = Field(0, ge=0, le=50)
    late_60_89: int = Field(0, ge=0, le=98, description="Times 60-89 days past due")
    dependents: Optional[int] = Field(None, ge=0, le=20)

    model_config = {"json_schema_extra": {"example": {
        "utilization": 0.85, "age": 34, "late_30_59": 1, "debt_ratio": 0.6,
        "monthly_income": 3200, "open_credit_lines": 6, "late_90": 1,
        "real_estate_loans": 0, "late_60_89": 0, "dependents": 2}}}


class Factor(BaseModel):
    feature: str
    value: Optional[float]
    contribution: float
    effect: str


class Prediction(BaseModel):
    default_probability: float
    risk_band: str
    flagged_high_risk: bool
    threshold: float
    top_factors: list[Factor]


def get_scorer() -> Scorer:
    if "scorer" not in state:
        raise HTTPException(503, state.get("error", "Model not loaded"))
    return state["scorer"]


@app.get("/health")
def health():
    scorer = state.get("scorer")
    if scorer is None:
        return {"status": "model_missing", "detail": state.get("error")}
    m = scorer.metadata
    return {"status": "ok", "data_source": m["data_source"], "trained_at": m["trained_at"],
            "threshold": m["threshold"], "test_roc_auc": m["metrics"]["xgboost_calibrated"]["roc_auc"]}


@app.get("/model-info")
def model_info():
    return get_scorer().metadata


@app.post("/predict", response_model=Prediction)
def predict(applicant: Applicant):
    return get_scorer().score([applicant.model_dump()])[0]


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")
