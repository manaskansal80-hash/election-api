from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
from fastapi.middleware.cors import CORSMiddleware

# -----------------------------
# APP INIT
# -----------------------------
app = FastAPI()

# CORS (frontend ke liye)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# LOAD DATA + MODELS (LOCAL PATH)
# -----------------------------

# Data
historic = pd.read_csv("data/historic_features.csv")
synthetic = pd.read_csv("data/synthetic_sentiment.csv")

# Models
rfr_model = joblib.load("models/rfr_vote_share_v1.pkl")
rfc_model = joblib.load("models/rfc_win_v1.pkl")
scaler_reg = joblib.load("models/scaler_reg.pkl")
scaler_cls = joblib.load("models/scaler_cls.pkl")
le_state = joblib.load("models/le_state.pkl")
le_party = joblib.load("models/le_party.pkl")

# -----------------------------
# REQUEST MODEL
# -----------------------------
class PredictRequest(BaseModel):
    state: str
    party: str

# -----------------------------
# CORE FUNCTION
# -----------------------------
def get_prediction(state, party):

    # merge data
    df = historic.merge(synthetic, on=["STATE", "PARTY"], how="left")
    df.fillna(0, inplace=True)

    # select row
    row = df[(df["STATE"] == state) & (df["PARTY"] == party)]

    if row.empty:
        return None

    row = row.copy()

    # extra features
    row["CURRENT_SENTIMENT"] = 0.0
    row["HISTORIC_WIN_RATE"] = 0.0
    row["SENTIMENT_DIFF"] = row["SYNTHETIC_SENTIMENT"] - row["CURRENT_SENTIMENT"]
    row["ISSUE_SCORE"] = 0.7

    # encoding
    try:
        row["STATE_ENC"] = le_state.transform(row["STATE"])
        row["PARTY_ENC"] = le_party.transform(row["PARTY"])
    except:
        return None

    # -----------------------------
    # FEATURE HANDLING
    # -----------------------------
    features_reg = list(scaler_reg.feature_names_in_)
    features_cls = list(scaler_cls.feature_names_in_)

    # missing columns add
    for col in features_reg:
        if col not in row.columns:
            row[col] = 0

    for col in features_cls:
        if col not in row.columns:
            row[col] = 0

    # correct order
    X_reg = scaler_reg.transform(row[features_reg])
    X_cls = scaler_cls.transform(row[features_cls])

    # prediction
    vote = rfr_model.predict(X_reg)[0]
    prob = rfc_model.predict_proba(X_cls)[0, 1]

    return {
        "state": state,
        "party": party,
        "predicted_vote_share": float(vote),
        "win_probability": float(prob),
        "will_win": int(prob > 0.5)
    }

# -----------------------------
# API ROUTES
# -----------------------------
@app.get("/")
def home():
    return {"message": "API running 🚀"}

@app.post("/predict")
def predict(req: PredictRequest):
    result = get_prediction(req.state, req.party)

    if result is None:
        return {"error": "Invalid state or party"}

    return result