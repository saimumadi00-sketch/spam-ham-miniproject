"""
FastAPI backend for the SMS Spam/Ham detector.

Loads the locally fine-tuned TF-IDF + Logistic Regression model
(no external AI API calls) and exposes a /predict endpoint.

Run with:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""
import re
import joblib
from pathlib import Path
from scipy.sparse import hstack
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="SMS Spam/Ham Detector", version="1.0.0")

# Allow the frontend (and a future Android app / any client) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Load model artifacts once at startup ----
word_vectorizer = joblib.load(MODEL_DIR / "word_vectorizer.joblib")
char_vectorizer = joblib.load(MODEL_DIR / "char_vectorizer.joblib")
classifier = joblib.load(MODEL_DIR / "classifier.joblib")


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class PredictResponse(BaseModel):
    label: str          # "spam" or "ham"
    is_spam: bool
    confidence: float   # probability of the predicted class, 0-1
    spam_probability: float  # raw probability of spam class, 0-1


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    cleaned = clean_text(text)
    X_word = word_vectorizer.transform([cleaned])
    X_char = char_vectorizer.transform([cleaned])
    X = hstack([X_word, X_char])

    pred = classifier.predict(X)[0]
    proba = classifier.predict_proba(X)[0]
    spam_proba = float(proba[1])
    is_spam = bool(pred == 1)
    confidence = spam_proba if is_spam else (1 - spam_proba)

    return PredictResponse(
        label="spam" if is_spam else "ham",
        is_spam=is_spam,
        confidence=round(confidence, 4),
        spam_probability=round(spam_proba, 4),
    )


# ---- Serve the static frontend ----
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def root():
    return FileResponse(FRONTEND_DIR / "index.html")
