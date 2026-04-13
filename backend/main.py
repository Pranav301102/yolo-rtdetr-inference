import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.services.model_registry import registry
from backend.routers import detection, health, models as models_router

# Add PyTorch's bundled CUDA DLLs to PATH so onnxruntime-gpu can find cuBLAS/cuDNN.
# Required on Windows when CUDA is provided by PyTorch rather than a system install.
try:
    import torch
    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if _torch_lib not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
except ImportError:
    pass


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


import traceback as _traceback
from fastapi import Request
from fastapi.responses import JSONResponse

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    import logging
    logging.getLogger("backend").error("Unhandled: %s", _traceback.format_exc())
    return JSONResponse(status_code=500, content={"detail": str(exc), "type": type(exc).__name__})

app.include_router(health.router)
app.include_router(models_router.router)
app.include_router(detection.router)


@app.get("/")
async def root():
    return {"message": "Object Detection API", "docs": "/docs"}
