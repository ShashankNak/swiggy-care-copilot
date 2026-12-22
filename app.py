"""Part F: Local FastAPI service exposing Swiggy Care Copilot endpoints."""

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Local REST API for refund-risk scoring, ticket triage, and grounded policy care assistance.",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory session store mapping session_id -> Memory
SESSIONS: dict[str, Memory] = {}


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    """Serve the local Swiggy Care Copilot web UI."""
    return FileResponse(STATIC_DIR / "index.html")


class OrderRiskRequest(BaseModel):
    order_id: str = Field(..., pattern=r"^ORD\d{6}$")
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., description="Date in YYYY-MM-DD or DD-MM-YYYY format")
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: str = Field(..., pattern=r"^(Metro|Tier-2)$")
    cuisine_category: str = Field(..., min_length=1)
    membership_level: str = Field(..., pattern=r"^(Basic|Silver|Gold)$")
    payment_mode: str = Field(..., min_length=1)
    weather: str = Field(..., pattern=r"^(Clear|Rain)$")
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18, le=100)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: bool = False


class TriageRequest(BaseModel):
    text: str = Field(..., min_length=1)


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)


@app.get("/health")
def health() -> dict:
    """Return service status and active refund-risk model version."""
    return {
        "status": "ok",
        "model_version": "v2",
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk")
def predict_risk_endpoint(payload: OrderRiskRequest) -> dict:
    """Score refund risk for a single cleaned order record."""
    order_dict = payload.model_dump()
    prob = predict_one(order_dict, version="v2")
    return {
        "order_id": payload.order_id,
        "risk_probability": round(float(prob), 6),
        "threshold": float(RISK_THRESHOLD),
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


@app.post("/triage")
def triage_endpoint(payload: TriageRequest) -> dict:
    """Classify an incoming care ticket into one of the six routing queues."""
    cleaned = payload.text.strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Ticket text must not be empty or whitespace.")
    category, confidence = classify_ticket(cleaned)
    return {
        "category": category,
        "confidence": round(float(confidence), 6),
    }


@app.post("/ask")
def ask_endpoint(payload: AskRequest) -> dict:
    """Run the tool-using care agent for a message within a persistent session_id."""
    msg = payload.message.strip()
    if not msg:
        raise HTTPException(status_code=422, detail="Message must not be empty or whitespace.")
    sid = payload.session_id.strip()
    if not sid:
        raise HTTPException(status_code=422, detail="session_id must not be empty or whitespace.")
    if sid not in SESSIONS:
        SESSIONS[sid] = Memory()
    result = run_agent(msg, session=SESSIONS[sid])
    return {
        "session_id": sid,
        "answer": result["answer"],
        "tools_called": result["tools_called"],
        "trace": result["trace"],
    }
