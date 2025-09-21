from fastapi import FastAPI, UploadFile, File, HTTPException
from contextlib import asynccontextmanager
import logging

from food_classifier import FoodClassifier
from schemas import PredictionResponse, HealthResponse

logger = logging.getLogger("uvicorn.error")
classifier: FoodClassifier | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global classifier
    try:
        classifier = FoodClassifier(weights_path="model_weights.pt")
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise RuntimeError("Model initialization failed") from e

    yield

    # Shutdown
    classifier = None
    logger.info("Model released")
app = FastAPI(
    title="Food Healthiness Classifier API",
    description="API for predicting whether food is Healthy or Unhealthy using EfficientNet-B4",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check API and model health"
)
def health():
    if classifier is None:
        return {
            "status": "error",
            "model_loaded": False,
            "device": None,
            "model_name": "EfficientNet-B4_v1",
            "version": "1.0.0",
            "detail": "Model not loaded"
        }
    else:
        return {
            "status": "ok",
            "model_loaded": True,
            "device": classifier.device,
            "model_name": "EfficientNet-B4_v1",
            "version": "1.0.0"
        }

@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict whether food is healthy or unhealthy"
)
async def predict(file: UploadFile = File(...)):
    # If no model is loaded
    if classifier is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    image_bytes = await file.read()

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    elif not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        result = classifier.predict(image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))  # client error
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))  # server error
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")  # server error

    return result
