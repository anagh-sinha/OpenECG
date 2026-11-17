from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from . import pipeline

app = FastAPI(title="OpenECG")
STATIC = Path(__file__).resolve().parent.parent / "static"


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/analyze")
async def analyze(image: UploadFile = File(...)):
    data = await image.read()
    return await run_in_threadpool(pipeline.analyze, data)   # keep the server responsive during inference
