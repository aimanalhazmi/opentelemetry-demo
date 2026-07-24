"""Minimal FastAPI /score wrapper shared by every detector service."""

import os

import uvicorn
from fastapi import FastAPI


def build_app(detector):
    app = FastAPI(title=f"fraud-{detector.name}")

    @app.get("/health")
    def health():
        return {"status": "ok", "detector": detector.name}

    @app.post("/score")
    def score(record: dict):
        return detector.score(record).toDict()

    return app


def run(detector, default_port=8000):
    port = int(os.environ.get("PORT", default_port))
    uvicorn.run(build_app(detector), host="0.0.0.0", port=port)
