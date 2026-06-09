import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import pickle
import os

# ─── 1. CHARGER LES DONNÉES ───────────────────────────────────────────────────
df = pd.read_csv("data/iam_logs.csv")
print(f"Dataset shape: {df.shape}")

# ─── 2. FEATURE ENGINEERING ───────────────────────────────────────────────────
# Extraire l'heure depuis le timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek  # 0=lundi, 6=dimanche

# Actions à haut risque (privilèges IAM)
PRIVILEGED_ACTIONS = ["iam:CreateUser", "iam:AttachRolePolicy",
                      "iam:DeleteUser", "iam:UpdateRole"]
df["is_privileged_action"] = df["action"].isin(PRIVILEGED_ACTIONS).astype(int)

# IP interne vs externe
# 192.168.x.x = réseau interne = normal
# 10.x.x.x = externe dans notre simulation = suspect
df["is_internal_ip"] = df["source_ip"].str.startswith("192.168").astype(int)

# Région connue (on considère ca-central-1 comme la région normale)
df["is_known_region"] = (df["region"] == "ca-central-1").astype(int)

# Convertir les booléens en int
df["mfa_used"] = df["mfa_used"].astype(int)
df["success"] = df["success"].astype(int)

# ─── 3. SÉLECTION DES FEATURES ────────────────────────────────────────────────
FEATURES = [
    "hour",
    "day_of_week",
    "is_privileged_action",
    "mfa_used",
    "success",
    "is_internal_ip",
    "is_known_region"
]

X = df[FEATURES]
y_true = df["is_anomaly"]  # labels réels (juste pour évaluation)

print(f"\nFeatures utilisées: {FEATURES}")
print(f"Distribution: {y_true.value_counts().to_dict()}")

# ─── 4. ENTRAÎNER LE MODÈLE ───────────────────────────────────────────────────
# contamination = proportion d'anomalies qu'on s'attend à voir (~5%)
# Plus c'est bas, plus le modèle est "strict"
model = IsolationForest(
    n_estimators=100,      # nombre d'arbres
    contamination=0.05,    # ~5% des données sont des anomalies
    random_state=42
)

model.fit(X)

# Isolation Forest retourne -1 pour anomalie, 1 pour normal
# On convertit en 0/1 pour matcher notre label
predictions_raw = model.predict(X)
predictions = (predictions_raw == -1).astype(int)  # -1 → 1 (anomalie), 1 → 0 (normal)

# ─── 5. ÉVALUATION ────────────────────────────────────────────────────────────
print("\n── Résultats ──")
print(classification_report(y_true, predictions, target_names=["Normal", "Anomalie"]))

# Score d'anomalie brut (plus négatif = plus anormal)
df["anomaly_score"] = model.score_samples(X)
# Normaliser entre 0 et 1 (1 = très anormal)
min_score = df["anomaly_score"].min()
max_score = df["anomaly_score"].max()
df["risk_score"] = 1 - (df["anomaly_score"] - min_score) / (max_score - min_score)

print(f"\nRisk score moyen (normal): {df[y_true==0]['risk_score'].mean():.3f}")
print(f"Risk score moyen (anomalie): {df[y_true==1]['risk_score'].mean():.3f}")

# ─── 6. SAUVEGARDER LE MODÈLE ─────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)

with open("model/isolation_forest.pkl", "wb") as f:
    pickle.dump(model, f)

# Sauvegarder aussi les metadata (features, min/max pour normalisation)
metadata = {
    "features": FEATURES,
    "min_score": float(min_score),
    "max_score": float(max_score)
}
import json
with open("model/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nModèle sauvegardé dans model/isolation_forest.pkl")
print("Metadata sauvegardées dans model/metadata.json")