from pathlib import Path
from typing import List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.data.preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "spam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "count_vectorizer.pkl"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Spam Mail Classification API",
    description="Classify emails as spam or ham using the trained MultinomialNB model.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(f"Vectorizer file not found at {VECTORIZER_PATH}")
    loaded_model = joblib.load(MODEL_PATH)
    loaded_vectorizer = joblib.load(VECTORIZER_PATH)
    return loaded_model, loaded_vectorizer


model, vectorizer = _load_artifacts()
FEATURE_NAMES = vectorizer.get_feature_names_out()
CLASSES = [str(c) for c in model.classes_]
SPAM_IDX = CLASSES.index("spam")
HAM_IDX = CLASSES.index("ham")
# Per-feature log-likelihood ratio: positive values indicate stronger spam signal
LOG_ODDS_DIFF = model.feature_log_prob_[SPAM_IDX] - model.feature_log_prob_[HAM_IDX]


class PredictRequest(BaseModel):
    email: str = Field(..., description="Raw email text to classify")


class BatchPredictRequest(BaseModel):
    emails: List[str] = Field(..., description="List of raw email texts to classify")


class TokenContribution(BaseModel):
    token: str
    count: int
    log_odds_impact: float
    direction: str


class PredictResponse(BaseModel):
    prediction: str
    is_spam: bool
    confidence: float
    probabilities: dict[str, float]
    cleaned_text: str
    matched_features: int
    top_signals: List[TokenContribution]


def _classify_single(raw_email: str) -> PredictResponse:
    cleaned = clean_text(raw_email)
    matrix = vectorizer.transform([cleaned])
    probs = model.predict_proba(matrix)[0]
    pred_idx = int(np.argmax(probs))
    prediction = CLASSES[pred_idx]

    prob_map = {cls: round(float(probs[i]), 6) for i, cls in enumerate(CLASSES)}

    row = matrix.tocoo()
    contributions: List[TokenContribution] = []
    for col_idx, count in zip(row.col, row.data):
        impact = float(LOG_ODDS_DIFF[col_idx] * count)
        contributions.append(
            TokenContribution(
                token=str(FEATURE_NAMES[col_idx]),
                count=int(count),
                log_odds_impact=round(impact, 4),
                direction="spam" if impact >= 0 else "ham",
            )
        )

    contributions.sort(key=lambda item: abs(item.log_odds_impact), reverse=True)

    return PredictResponse(
        prediction=prediction,
        is_spam=(prediction == "spam"),
        confidence=round(float(probs[pred_idx]), 6),
        probabilities=prob_map,
        cleaned_text=cleaned,
        matched_features=len(row.col),
        top_signals=contributions[:10],
    )


@app.get("/")
def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_type": type(model).__name__,
        "model_path": str(MODEL_PATH),
        "vectorizer_type": type(vectorizer).__name__,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "ngram_range": list(vectorizer.ngram_range),
        "classes": CLASSES,
    }


@app.post("/api/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    if not payload.email or not payload.email.strip():
        raise HTTPException(status_code=400, detail="Email text cannot be empty.")
    return _classify_single(payload.email)


@app.post("/api/predict-batch")
def predict_batch(payload: BatchPredictRequest):
    cleaned_inputs = [e for e in payload.emails if e and e.strip()]
    if not cleaned_inputs:
        raise HTTPException(status_code=400, detail="Provide at least one non-empty email.")
    if len(cleaned_inputs) > 200:
        raise HTTPException(status_code=400, detail="Batch size is limited to 200 emails per request.")

    results = []
    spam_count = 0
    for idx, email_text in enumerate(cleaned_inputs):
        res = _classify_single(email_text)
        if res.is_spam:
            spam_count += 1
        results.append(
            {
                "index": idx + 1,
                "email_preview": email_text.strip()[:140],
                "prediction": res.prediction,
                "is_spam": res.is_spam,
                "confidence": res.confidence,
                "probabilities": res.probabilities,
                "matched_features": res.matched_features,
            }
        )

    return {
        "total": len(results),
        "spam_count": spam_count,
        "ham_count": len(results) - spam_count,
        "results": results,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.app:app", host="127.0.0.1", port=8000, reload=True)
