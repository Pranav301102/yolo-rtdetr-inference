from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.services.model_registry import registry
from backend.routers import detection, health, models as models_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading inference engines...")
    registry.load_all()
    yield
    print("Shutting down, releasing engines...")
    registry.teardown()


app = FastAPI(
    title="Object Detection Inference API",
    description="FastAPI backend for YOLOv8 + RT-DETR inference with PyTorch, ONNX, and TensorRT backends.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(models_router.router)
app.include_router(detection.router)


@app.get("/")
async def root():
    return {"message": "Object Detection API", "docs": "/docs"}
