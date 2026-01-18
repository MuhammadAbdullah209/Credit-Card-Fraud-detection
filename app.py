from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

# Enable CORS for Lovable
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

model = joblib.load("credit_card_fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

class Transaction(BaseModel):
    features: list

@app.post("/predict")
def predict(transaction: Transaction):
    X = np.array(transaction.features).reshape(1, -1)
    X_scaled = scaler.transform(X)

    pred = model.predict(X_scaled)[0]
    prob = model.predict_proba(X_scaled)[0][1]

    return {
        "fraud": int(pred),
        "fraud_probability": round(float(prob), 4)
    }

@app.get("/")
def root():
    return {"status": "Fraud Detection API is running"}
