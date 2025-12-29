from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI()

# Allow frontend requests (local + production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace "*" with your Vercel domain in production
    allow_methods=["*"],
    allow_credentials=False,
    allow_headers=["*"],
)

# Load model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "decision_tree_model.pkl")
model = joblib.load(MODEL_PATH)

class LoanRequest(BaseModel):
    age: int
    income: int
    credit_score: int

@app.get("/")
def home():
    return {"status": "API is online"}

@app.post("/predict")
def predict(request: LoanRequest):
    data = np.array([[request.age, request.income, request.credit_score]])
    prediction = model.predict(data)
    result = "Approved" if int(prediction[0]) == 1 else "Rejected"
    return {"loan_status": result}