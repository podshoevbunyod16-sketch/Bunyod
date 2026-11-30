"""API route modules for ModelForge AI."""

from modelforge.api.routes.datasets import router as datasets_router
from modelforge.api.routes.inference import router as inference_router
from modelforge.api.routes.models import router as models_router
from modelforge.api.routes.training import router as training_router

__all__ = [
    "datasets_router",
    "inference_router",
    "models_router",
    "training_router",
]
