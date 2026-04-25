"""
Telco Churn API — FastAPI Application
=======================================
Exposes:
  POST /predict          — direct ML prediction (structured input)
  POST /chat             — single-turn chatbot message (stateless)
  POST /chat/session     — multi-turn session (stateful, session_id-based)
  DELETE /chat/session   — clear a session
  GET  /health           — health check
  GET  /metrics          — model metrics
  GET  /docs             — auto-generated Swagger UI (built-in)
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot.pipeline import ChurnConversation, ChurnPredictor, engineer_features, DEFAULT_LLM

# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────
app = FastAPI(
    title="Telco Churn Prediction API",
    description=(
        "AI-powered customer churn prediction. "
        "Use /predict for direct ML scoring or /chat/* for the conversational interface."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

# ─────────────────────────────────────────────
# Shared state
# ─────────────────────────────────────────────
predictor = ChurnPredictor()
sessions: dict[str, ChurnConversation] = {}   # session_id → conversation


# ─────────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────────
class CustomerInput(BaseModel):
    gender:             str   = Field(..., example="Male")
    Senior_Citizen:     int   = Field(..., example=0)
    Is_Married:         str   = Field(..., example="Yes")
    Dependents:         str   = Field(..., example="No")
    tenure:             int   = Field(..., example=12)
    Phone_Service:      str   = Field(..., example="Yes")
    Dual:               str   = Field(..., example="No")
    Internet_Service:   str   = Field(..., example="Fiber optic")
    Online_Security:    str   = Field(..., example="No")
    Online_Backup:      str   = Field(..., example="No")
    Device_Protection:  str   = Field(..., example="No")
    Tech_Support:       str   = Field(..., example="No")
    Streaming_TV:       str   = Field(..., example="Yes")
    Streaming_Movies:   str   = Field(..., example="Yes")
    Contract:           str   = Field(..., example="Month-to-month")
    Paperless_Billing:  str   = Field(..., example="Yes")
    Payment_Method:     str   = Field(..., example="Electronic check")
    Monthly_Charges:    float = Field(..., example=75.35)
    Total_Charges:      float = Field(..., example=904.2)

class PredictionResponse(BaseModel):
    prediction:  int
    label:       str
    risk_level:  str
    probability: float
    top_factors: list[str]
    roc_auc:     Any

class ChatRequest(BaseModel):
    message:    str
    session_id: Optional[str] = None
    llm_model:  str = DEFAULT_LLM

class ChatResponse(BaseModel):
    session_id: str
    reply:      str
    done:       bool
    collected:  Optional[dict] = None
    prediction: Optional[dict] = None

class SessionStartResponse(BaseModel):
    session_id: str
    message:    str


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    return {"status": "ok", "model": "churn_model.pkl", "version": "1.0.0"}


@app.get("/metrics", tags=["System"])
def model_metrics():
    with open(ARTIFACTS_DIR / "metrics.json") as f:
        metrics = json.load(f)
    with open(ARTIFACTS_DIR / "feature_importance.json") as f:
        importance = json.load(f)
    return {"metrics": metrics, "top_features": importance}


@app.post("/predict", response_model=PredictionResponse, tags=["ML Model"])
def predict(customer: CustomerInput):
    """
    Direct ML prediction endpoint.
    Provide all customer fields as JSON and receive an instant churn prediction.
    """
    try:
        result = predictor.predict(customer.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/session/start", response_model=SessionStartResponse, tags=["Chatbot"])
def start_session(llm_model: str = DEFAULT_LLM):
    """
    Start a new conversational session.
    Returns a session_id to use in subsequent /chat/session calls.
    """
    session_id = str(uuid.uuid4())
    conv = ChurnConversation(llm_model=llm_model)
    sessions[session_id] = conv

    # Initial greeting
    greeting_messages = conv.history + [{
        "role": "user",
        "content": "Hello! I need to assess a customer's churn risk."
    }]
    try:
        greeting = conv.llm.chat(greeting_messages)
        conv.history.append({"role": "user",      "content": "Hello! I need to assess a customer's churn risk."})
        conv.history.append({"role": "assistant",  "content": greeting})
    except RuntimeError as e:
        greeting = (
            "Hi! I'm ChurnBot. I'll help you assess churn risk. "
            "Please tell me about the customer — let's start with their gender and whether they're a senior citizen."
        )
        conv.history.append({"role": "user",      "content": "Hello! I need to assess a customer's churn risk."})
        conv.history.append({"role": "assistant",  "content": greeting})

    return {"session_id": session_id, "message": greeting}


@app.post("/chat/session", response_model=ChatResponse, tags=["Chatbot"])
def chat_session(req: ChatRequest):
    """
    Send a message in an existing session.
    Pass the session_id returned from /chat/session/start.
    """
    if not req.session_id or req.session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found. Start one at POST /chat/session/start"
        )

    conv = sessions[req.session_id]
    if conv.done:
        raise HTTPException(
            status_code=400,
            detail="Session is complete. Start a new session to predict another customer."
        )

    try:
        reply = conv.chat(req.message)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    prediction_result = None
    if conv.done:
        prediction_result = predictor.predict(conv.collected)

    return ChatResponse(
        session_id  = req.session_id,
        reply       = reply,
        done        = conv.done,
        collected   = conv.collected if conv.done else None,
        prediction  = prediction_result,
    )


@app.delete("/chat/session/{session_id}", tags=["Chatbot"])
def delete_session(session_id: str):
    """Clear a conversation session."""
    if session_id in sessions:
        del sessions[session_id]
        return {"message": f"Session {session_id} cleared."}
    raise HTTPException(status_code=404, detail="Session not found.")


@app.post("/chat", response_model=ChatResponse, tags=["Chatbot"])
def chat_stateless(req: ChatRequest):
    """
    Stateless single-turn chat.
    Creates a temporary session, processes the message, and returns the reply.
    Each call is independent — use /chat/session for multi-turn conversations.
    """
    session_id = str(uuid.uuid4())
    conv = ChurnConversation(llm_model=req.llm_model)
    sessions[session_id] = conv

    try:
        reply = conv.chat(req.message)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return ChatResponse(
        session_id=session_id,
        reply=reply,
        done=conv.done,
    )


# ─────────────────────────────────────────────
# Run directly
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
