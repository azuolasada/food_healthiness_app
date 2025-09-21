from pydantic import BaseModel, Field

class PredictionResponse(BaseModel):
    prediction: str = Field(..., description="Predicted class label (Healthy or Unhealthy)")
    probability: float = Field(..., description="Model confidence score as a percentage (0–100)")

class HealthResponse(BaseModel):
    status: str = Field(..., description="Overall API status (ok or error)")
    model_loaded: bool = Field(..., description="Whether the model is successfully loaded")
    device: str | None = Field(None, description="Device used for inference (cpu or cuda)")
    model_name: str = Field(..., description="The ML model name (EfficientNet-B4 variant)")
    version: str = Field(..., description="API version")
    detail: str | None = Field(None, description="Optional error details if status=error")