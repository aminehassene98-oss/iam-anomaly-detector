from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import json
import numpy as np
from datetime import datetime

# ─── 1. CHARGER LE MODÈLE AU DÉMARRAGE ────────────────────────────────────────
# On charge une seule fois quand l'API démarre, pas à chaque requête
with open("model/isolation_forest.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/metadata.json", "r") as f:
    metadata = json.load(f)

FEATURES = metadata["features"]
MIN_SCORE = metadata["min_score"]
MAX_SCORE = metadata["max_score"]

# ─── 2. DÉFINIR L'APP ─────────────────────────────────────────────────────────
app = FastAPI(
    title="IAM Anomaly Detector",
    description="Détecte les comportements suspects dans les logs IAM en temps réel",
    version="1.0.0"
)

# ─── 3. DÉFINIR LE SCHÉMA D'INPUT ─────────────────────────────────────────────
# Pydantic valide automatiquement que les données reçues ont le bon format
# Si un champ manque ou a le mauvais type → erreur 422 automatique
class IAMEvent(BaseModel):
    timestamp: str          # "2026-06-08T03:22:00"
    user_id: str            # "user_4"
    action: str             # "iam:CreateUser"
    source_ip: str          # "10.254.17.3"
    region: str             # "ca-central-1"
    success: bool           # true / false
    mfa_used: bool          # true / false

# ─── 4. FONCTION DE FEATURE ENGINEERING ──────────────────────────────────────
# Même logique que dans train.py — DOIT être identique sinon le modèle reçoit
# des données dans un format qu'il n'a pas appris
PRIVILEGED_ACTIONS = [
    "iam:CreateUser", "iam:AttachRolePolicy",
    "iam:DeleteUser", "iam:UpdateRole"
]

def extract_features(event: IAMEvent) -> list:
    ts = datetime.fromisoformat(event.timestamp)
    
    hour = ts.hour
    day_of_week = ts.weekday()
    is_privileged_action = int(event.action in PRIVILEGED_ACTIONS)
    mfa_used = int(event.mfa_used)
    success = int(event.success)
    is_internal_ip = int(event.source_ip.startswith("192.168"))
    is_known_region = int(event.region == "ca-central-1")

    return [hour, day_of_week, is_privileged_action,
            mfa_used, success, is_internal_ip, is_known_region]

def compute_risk_score(raw_score: float) -> float:
    # Normaliser entre 0 et 1 avec les min/max du training
    # Clamp entre 0 et 1 au cas où un score dépasse les bornes du training
    normalized = 1 - (raw_score - MIN_SCORE) / (MAX_SCORE - MIN_SCORE)
    return float(np.clip(normalized, 0.0, 1.0))

def get_risk_level(score: float) -> str:
    if score >= 0.75:
        return "HIGH"
    elif score >= 0.45:
        return "MEDIUM"
    else:
        return "LOW"

# ─── 5. LES ENDPOINTS ─────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "online", "model": "IsolationForest v1.0"}

@app.get("/health")
def health():
    return {"status": "healthy", "features": FEATURES}

@app.post("/analyze")
def analyze_event(event: IAMEvent):
    """
    Reçoit un event IAM et retourne un risk score entre 0 et 1.
    Score > 0.75 = HIGH risk, 0.45-0.75 = MEDIUM, < 0.45 = LOW
    """
    try:
        # Extraire les features
        features = extract_features(event)
        features_array = np.array(features).reshape(1, -1)

        # Prédiction
        raw_score = model.score_samples(features_array)[0]
        risk_score = compute_risk_score(raw_score)
        is_anomaly = risk_score >= 0.75

        return {
            "user_id": event.user_id,
            "timestamp": event.timestamp,
            "action": event.action,
            "risk_score": round(risk_score, 4),
            "risk_level": get_risk_level(risk_score),
            "is_anomaly": is_anomaly,
            "features_used": dict(zip(FEATURES, features))
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/batch")
def analyze_batch(events: list[IAMEvent]):
    """
    Analyse plusieurs events en une seule requête.
    Utile pour analyser un fichier de logs complet.
    """
    if len(events) > 500:
        raise HTTPException(
            status_code=400,
            detail="Maximum 500 events par batch"
        )
    
    results = [analyze_event(e) for e in events]
    high_risk = [r for r in results if r["risk_level"] == "HIGH"]

    return {
        "total_analyzed": len(results),
        "high_risk_count": len(high_risk),
        "results": results
    }