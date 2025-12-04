from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
import time


model = joblib.load("models/tfidf/model_tfidf_svm.pkl")
vectorizer = joblib.load("models/tfidf/vectorizer_tfidf.pkl")

app = FastAPI(title="TF-IDF + SVM Ticket Classifier")


REQUEST_COUNT = Counter("request_count", "Number of prediction requests")
PREDICTION_LATENCY = Histogram("prediction_latency_seconds", "Latency per prediction")

class Ticket(BaseModel):
    text: str

@app.post("/predict")
def predict(ticket: Ticket):
    start = time.time()
    REQUEST_COUNT.inc()
    
    X = vectorizer.transform([ticket.text])
    pred = model.predict(X)[0]

    latency = time.time() - start
    PREDICTION_LATENCY.observe(latency)
    return {"category": pred, "latency": latency}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
