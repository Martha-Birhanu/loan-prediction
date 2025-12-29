from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI()

# Permissive CORS (safe to keep when serving same-origin; tighten later if splitting)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_credentials=False,
    allow_headers=["*"],
)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(BASE_DIR, "static")
MODEL_PATH = os.path.join(BASE_DIR, "models", "decision_tree_model.pkl")

# Serve /static/* if you add assets later
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Load model once
model = joblib.load(MODEL_PATH)

class LoanRequest(BaseModel):
    age: int
    income: int
    credit_score: int

# Serve the frontend at the root
@app.get("/")
def frontend():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

# Health endpoint (optional)
@app.get("/health")
def health():
    return {"status": "API is online"}

# Prediction endpoint
@app.post("/predict")
def predict(request: LoanRequest):
    data = np.array([[request.age, request.income, request.credit_score]])
    prediction = model.predict(data)
    result = "Approved" if int(prediction[0]) == 1 else "Rejected"
    return {"loan_status": result}