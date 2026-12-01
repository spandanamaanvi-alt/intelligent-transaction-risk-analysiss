from pathlib import Path
from io import BytesIO
import json
import os
import joblib
import numpy as np
import pandas as pd

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "artifacts" / "fraud_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
FRONTEND_DIR = ROOT / "frontend"

FEATURES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

THRESHOLD = 0.50

app = FastAPI(
    title="Online Transaction Fraud Detection API",
    version="1.0.0"
)

# Enable CORS for external frontends (e.g. running on port 5500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Model cache in memory to avoid reloading 35MB model on every request
_cached_model = None


def load_model():
    global _cached_model
    if _cached_model is not None:
        return _cached_model

    if MODEL_PATH.exists():
        try:
            _cached_model = joblib.load(MODEL_PATH)
            return _cached_model
        except Exception as exc:
            raise RuntimeError(
                f"Trained model at {MODEL_PATH} could not be loaded: {exc}"
            ) from exc

    raise RuntimeError(
        f"Trained model not found at {MODEL_PATH}. "
        "Ensure artifacts/fraud_model.joblib is present or run python train_model.py first."
    )


@app.on_event("startup")
def startup_event():
    print(f"Project ROOT: {ROOT}")
    if not FRONTEND_DIR.exists() or not (FRONTEND_DIR / "index.html").exists():
        print(f"Warning: Frontend index.html not found at {FRONTEND_DIR / 'index.html'}")
    if not METRICS_PATH.exists():
        print(f"Warning: Metrics file not found at {METRICS_PATH}")
    try:
        load_model()
        print(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as exc:
        print(f"Warning: Model could not be preloaded: {exc}")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_ready": MODEL_PATH.exists()
    }


@app.get("/api/metrics")
def get_metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation metrics not found. Train the model first."
        )
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load metrics: {exc}"
        )


@app.post("/api/predict-csv")
async def predict_csv(
    file: UploadFile = File(...),
    usual_average: float = Form(0.0),
    usual_std: float = Form(0.0)
):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    try:
        content = await file.read()
        df = pd.read_csv(BytesIO(content))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read CSV: {exc}"
        )

    missing = [
        col for col in FEATURES
        if col not in df.columns
    ]

    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                "CSV is missing required columns: "
                + ", ".join(missing)
            )
        )

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="Uploaded CSV has no rows."
        )

    X = df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    try:
        model = load_model()
        probabilities = model.predict_proba(X)[:, 1]
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}"
        )

    # Behaviour Deviation Alert calculation
    baseline_valid = (usual_average > 0 and usual_std > 0)
    results = []

    for index, (amount, probability) in enumerate(
        zip(df["Amount"].fillna(0), probabilities)
    ):
        amount = float(amount)
        z_score = None
        behaviour_alert = False

        if baseline_valid:
            z_score = (amount - usual_average) / usual_std
            if z_score >= 2.5 or amount >= 3.0 * usual_average:
                behaviour_alert = True

        if behaviour_alert:
            reason = (
                "Transaction amount is unusually high "
                "compared with the supplied spending baseline."
            )
        elif baseline_valid:
            reason = "No behaviour deviation detected."
        else:
            reason = "No spending baseline supplied."

        prediction = (
            "Potential Fraud"
            if probability >= THRESHOLD
            else "Likely Legitimate"
        )

        results.append({
            "row": index + 1,
            "amount": round(amount, 2),
            "fraud_probability": round(float(probability) * 100, 2),
            "prediction": prediction,
            "behaviour_alert": behaviour_alert,
            "z_score": (
                round(float(z_score), 2)
                if z_score is not None
                else None
            ),
            "behaviour_reason": reason
        })

    fraud_count = sum(
        r["prediction"] == "Potential Fraud"
        for r in results
    )
    legitimate_count = len(results) - fraud_count
    behaviour_count = sum(
        r["behaviour_alert"]
        for r in results
    )

    return {
        "filename": file.filename,
        "rows_processed": len(results),
        "fraud_count": fraud_count,
        "legitimate_count": legitimate_count,
        "behaviour_alert_count": behaviour_count,
        "baseline_used": baseline_valid,
        "threshold_percent": THRESHOLD * 100,
        "results": results
    }


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Frontend index.html not found at {index_path}."
        )
    return FileResponse(index_path)


# Mount frontend static assets (style.css, script.js)
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print(f"Starting Fraud Detection Server on http://0.0.0.0:{port} ...")
    uvicorn.run(app, host="0.0.0.0", port=port)
