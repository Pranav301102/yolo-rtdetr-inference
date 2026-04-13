from fastapi import APIRouter, HTTPException
from backend.schemas.response import ModelInfo
from backend.services.model_registry import registry

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=list[ModelInfo])
async def list_models():
    return [ModelInfo(**m) for m in registry.list_models()]


@router.get("/{model_id}/{backend}", response_model=ModelInfo)
async def get_model_info(model_id: str, backend: str):
    engine = registry.get(model_id, backend)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Model {model_id}/{backend} not loaded")
    info = engine.model_info.copy()
    info["warmup_done"] = (model_id, backend) in registry._warmup_done
    return ModelInfo(**info)
