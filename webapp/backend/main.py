"""FastAPI app: the API of the YouTube Views Predictor and the built React site, served together.

Run from the project folder:   uvicorn webapp.backend.main:app --port 8000
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from .model_service import Predictor, VideoInput, resolve_upload
from .project_data import ProjectData

logging.basicConfig(level=logging.INFO)
FRONTEND_DIST = os.environ.get(
    "FRONTEND_DIST", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend", "dist"))

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # the models and the data are loaded once, when the server starts
    predictor = Predictor()
    state["predictor"] = predictor
    state["project"] = ProjectData(predictor)
    yield
    state.clear()


app = FastAPI(title="YouTube Views Predictor API", version="2.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    category: str
    duration_seconds: float = Field(gt=0, le=24 * 3600)
    subscribers: float = Field(ge=0, le=1_000_000_000)
    days_after_upload: int = Field(ge=1, le=7300)
    upload_weekday: int | None = Field(default=None, ge=0, le=6, description="0 = Monday ... 6 = Sunday")
    upload_month: int | None = Field(default=None, ge=1, le=12)
    upload_date: date | None = Field(default=None, description="If given, weekday and month are taken from it")
    n_tags: int = Field(ge=0, le=500)
    description: str = Field(default="", max_length=5000)

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Add a title to see your prediction.")
        return v


def get(name: str):
    if name not in state:
        raise HTTPException(503, "The model is still loading.")
    return state[name]


@app.post("/api/predict")
def predict(req: PredictRequest):
    p: Predictor = get("predictor")
    if req.category not in p.categories:
        raise HTTPException(422, f"Unknown category. Use one of: {', '.join(p.categories)}")
    weekday, month = resolve_upload(req.days_after_upload, req.upload_weekday, req.upload_month, req.upload_date)
    v = VideoInput(title=req.title, category=req.category, duration_seconds=req.duration_seconds,
                   subscribers=req.subscribers, days_after_upload=req.days_after_upload, upload_weekday=weekday,
                   upload_month=month, n_tags=req.n_tags, description=req.description)
    return p.predict(v)


@app.get("/api/results")
def results():
    return get("project").results


@app.get("/api/explore")
def explore(category: Annotated[list[str] | None, Query()] = None,
            min_duration: float | None = None, max_duration: float | None = None,
            min_subscribers: float | None = None, max_subscribers: float | None = None,
            q: str | None = None):
    return get("project").explore(category, min_duration, max_duration, min_subscribers, max_subscribers, q)


@app.get("/api/health")
def health():
    return {"ok": "predictor" in state}


@app.exception_handler(404)
async def not_found(request: Request, exc):
    # unknown /api paths stay 404; every other path gets the single-page app
    if request.url.path.startswith("/api") or not os.path.exists(os.path.join(FRONTEND_DIST, "index.html")):
        detail = getattr(exc, "detail", "Not found")
        return JSONResponse({"detail": detail}, status_code=404)
    return FileResponse(os.path.join(FRONTEND_DIST, "index.html"))


if os.path.isdir(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="site")
