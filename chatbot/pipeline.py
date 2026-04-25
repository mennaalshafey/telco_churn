"""
Chatbot Pipeline — LLM-powered churn prediction assistant
==========================================================
Uses Ollama (open-source) as the LLM backend.
The conversation flow:
  1. Greet the marketing analyst
  2. Collect all required customer fields via natural language
  3. Confirm the collected data
  4. Run the ML model and return a human-readable prediction + explanation

Supported Ollama models: llama3, mistral, phi3, gemma2
"""

from __future__ import annotations

import json
import re
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Any
import requests

# ─────────────────────────────────────────────
# Paths & config
# ─────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent.parent
MODEL_PATH    = ROOT / "artifacts" / "churn_model.pkl"
METRICS_PATH  = ROOT / "artifacts" / "metrics.json"
FEAT_IMP_PATH = ROOT / "artifacts" / "feature_importance.json"

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_LLM     = "mistral"          # change to any locally pulled model


# ─────────────────────────────────────────────
# System prompt — defines the assistant persona
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are ChurnBot, an AI assistant for the marketing analytics team at a telecom company.
Your job is to gather customer information through natural, friendly conversation and predict whether
that customer is likely to churn (leave the company).

RULES:
1. Ask for one or two fields at a time — keep it conversational, not a form dump.
2. When the user gives values, acknowledge them warmly and move on.
3. Once you have ALL required fields, output a JSON block wrapped in ```json ... ``` with ALL the fields.
4. Required fields and their accepted values:
   - gender: "Male" or "Female"
   - Senior_Citizen: 1 (yes) or 0 (no)
   - Is_Married: "Yes" or "No"
   - Dependents: "Yes" or "No"
   - tenure: integer (months with the company)
   - Phone_Service: "Yes" or "No"
   - Dual: "Yes", "No", or "No phone service"
   - Internet_Service: "DSL", "Fiber optic", or "No"
   - Online_Security: "Yes", "No", or "No internet service"
   - Online_Backup: "Yes", "No", or "No internet service"
   - Device_Protection: "Yes", "No", or "No internet service"
   - Tech_Support: "Yes", "No", or "No internet service"
   - Streaming_TV: "Yes", "No", or "No internet service"
   - Streaming_Movies: "Yes", "No", or "No internet service"
   - Contract: "Month-to-month", "One year", or "Two year"
   - Paperless_Billing: "Yes" or "No"
   - Payment_Method: "Electronic check", "Mailed check", "Bank transfer (automatic)", or "Credit card (automatic)"
   - Monthly_Charges: number (USD)
   - Total_Charges: number (USD)
5. Map natural language to correct values (e.g., "fiber" → "Fiber optic", "no contract" → "Month-to-month").
6. If a value is ambiguous, ask for clarification.
7. Do NOT make up values — only use what the user provides.
8. Keep responses concise (2-4 sentences max per turn).
"""

PREDICTION_EXPLAINER_PROMPT = """You are ChurnBot. The ML model just ran. Present the result clearly.

Customer data: {customer_data}
Prediction: {prediction}  (1 = will churn, 0 = will NOT churn)
Probability of churning: {probability:.1%}
Top risk factors: {top_factors}
Model confidence (ROC-AUC): {roc_auc}

Write a SHORT (3-5 sentence) business-friendly explanation:
- State clearly if this customer is HIGH or LOW churn risk
- Give the probability
- Mention 2-3 key reasons driving the prediction
- Suggest one actionable retention recommendation
Do NOT use bullet points. Write in flowing business prose.
"""


# ─────────────────────────────────────────────
# Feature engineering (mirrors train.py)
# ─────────────────────────────────────────────
def engineer_features(row: dict) -> dict:
    tenure    = float(row.get("tenure", 1))
    monthly   = float(row.get("Monthly_Charges", 0))
    total     = float(row.get("Total_Charges", 0))
    contract  = str(row.get("Contract", "Month-to-month"))

    addon_cols = [
        "Online_Security", "Online_Backup", "Device_Protection",
        "Tech_Support", "Streaming_TV", "Streaming_Movies",
    ]
    num_addons = sum(1 for c in addon_cols if str(row.get(c, "")).lower() == "yes")

    row["avg_monthly_spend"]  = total / tenure if tenure > 0 else monthly
    row["num_addons"]         = num_addons
    row["long_term_contract"] = 1 if contract in ("One year", "Two year", "Two years") else 0
    return row


# ─────────────────────────────────────────────
# Ollama LLM helper
# ─────────────────────────────────────────────
class OllamaClient:
    def __init__(self, model: str = DEFAULT_LLM, base_url: str = OLLAMA_BASE_URL):
        self.model    = model
        self.base_url = base_url

    def chat(self, messages: list[dict]) -> str:
        """Send a chat request to Ollama and return the assistant reply."""
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json={"model": self.model, "messages": messages, "stream": False},
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url}. "
                "Make sure Ollama is running: `ollama serve` and the model is pulled: `ollama pull mistral`"
            )

    def generate(self, prompt: str) -> str:
        """Simple generate (no chat history)."""
        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["response"]
        except requests.exceptions.ConnectionError:
            raise RuntimeError("Cannot reach Ollama. Start it with `ollama serve`.")


# ─────────────────────────────────────────────
# JSON extractor — parse model output
# ─────────────────────────────────────────────
def extract_json_from_reply(text: str) -> dict | None:
    """Extract a ```json ... ``` block from LLM reply, if present."""
    match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
    # Fallback: try parsing the whole thing as JSON
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None


REQUIRED_FIELDS = [
    "gender", "Senior_Citizen", "Is_Married", "Dependents", "tenure",
    "Phone_Service", "Dual", "Internet_Service", "Online_Security",
    "Online_Backup", "Device_Protection", "Tech_Support", "Streaming_TV",
    "Streaming_Movies", "Contract", "Paperless_Billing", "Payment_Method",
    "Monthly_Charges", "Total_Charges",
]


def all_fields_present(data: dict) -> bool:
    return all(f in data and data[f] is not None for f in REQUIRED_FIELDS)


# ─────────────────────────────────────────────
# ML Predictor
# ─────────────────────────────────────────────
class ChurnPredictor:
    def __init__(self):
        self.pipeline = joblib.load(MODEL_PATH)
        with open(METRICS_PATH) as f:
            self.metrics = json.load(f)
        with open(FEAT_IMP_PATH) as f:
            self.feature_importance = json.load(f)

    def predict(self, customer: dict) -> dict:
        customer = engineer_features(dict(customer))
        df = pd.DataFrame([customer])

        # Coerce types
        for col in ["tenure", "Senior_Citizen", "Monthly_Charges", "Total_Charges",
                    "avg_monthly_spend", "num_addons", "long_term_contract"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        prediction  = int(self.pipeline.predict(df)[0])
        probability = float(self.pipeline.predict_proba(df)[0][1])
        top_factors = [item["feature"] for item in self.feature_importance[:3]]

        return {
            "prediction":  prediction,
            "probability": probability,
            "label":       "CHURN" if prediction == 1 else "NO CHURN",
            "risk_level":  "HIGH" if probability >= 0.5 else "LOW",
            "top_factors": top_factors,
            "roc_auc":     self.metrics.get("roc_auc", "N/A"),
        }


# ─────────────────────────────────────────────
# Conversation Session
# ─────────────────────────────────────────────
class ChurnConversation:
    """Stateful conversation session for one marketing analyst query."""

    def __init__(self, llm_model: str = DEFAULT_LLM):
        self.llm       = OllamaClient(model=llm_model)
        self.predictor = ChurnPredictor()
        self.history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.collected: dict     = {}
        self.done: bool          = False

    def chat(self, user_message: str) -> str:
        """Process a user turn and return the assistant reply."""
        self.history.append({"role": "user", "content": user_message})

        # ── Ask LLM to respond ──
        reply = self.llm.chat(self.history)
        self.history.append({"role": "assistant", "content": reply})

        # ── Check if LLM included a complete JSON block ──
        extracted = extract_json_from_reply(reply)
        if extracted and all_fields_present(extracted):
            self.collected = extracted
            result   = self.predictor.predict(extracted)
            explainer_prompt = PREDICTION_EXPLAINER_PROMPT.format(
                customer_data=json.dumps(extracted, indent=2),
                prediction=result["prediction"],
                probability=result["probability"],
                top_factors=", ".join(result["top_factors"]),
                roc_auc=result["roc_auc"],
            )
            explanation = self.llm.generate(explainer_prompt)
            self.done = True

            final_reply = (
                f"{explanation}\n\n"
                f"---\n"
                f"**Model Output** | Risk: **{result['risk_level']}** | "
                f"Churn Probability: **{result['probability']:.1%}** | "
                f"Prediction: **{result['label']}**"
            )
            return final_reply

        return reply

    def reset(self):
        self.history  = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.collected = {}
        self.done      = False


# ─────────────────────────────────────────────
# CLI Demo
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🤖 ChurnBot — Telco Churn Prediction Assistant")
    print("   Type 'quit' to exit | 'reset' to start over\n")
    print("─" * 60)

    session = ChurnConversation()

    # Open with a greeting
    greeting = session.llm.chat(session.history + [
        {"role": "user", "content": "Hello, I need to check a customer's churn risk."}
    ])
    print(f"ChurnBot: {greeting}\n")
    session.history.append({"role": "user",      "content": "Hello, I need to check a customer's churn risk."})
    session.history.append({"role": "assistant", "content": greeting})

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("ChurnBot: Goodbye! 👋")
            break
        if user_input.lower() == "reset":
            session.reset()
            print("ChurnBot: Session reset. Tell me about a customer!\n")
            continue

        reply = session.chat(user_input)
        print(f"\nChurnBot: {reply}\n")

        if session.done:
            cont = input("Run another prediction? (yes/no): ").strip().lower()
            if cont == "yes":
                session.reset()
                print("ChurnBot: Sure! Tell me about the next customer.\n")
            else:
                print("ChurnBot: Goodbye! 👋")
                break
