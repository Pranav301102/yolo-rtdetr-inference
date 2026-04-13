from fastapi import APIRouter
from backend.schemas.response import HealthResponse
from backend.services.model_registry import registry

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health():
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    except Exception:
        cuda_available = False
        gpu_name = None

    return HealthResponse(
        status="ok",
        gpu=gpu_name,
        models_loaded=len(registry._engines),
        cuda_available=cuda_available,
    )
