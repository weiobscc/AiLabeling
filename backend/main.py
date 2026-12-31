"""AiLabeling Backend —— FastAPI + SQLite 后端入口。

启动方式（在项目根目录）：
    python -m backend.main --host 127.0.0.1 --port 8100 --reload
"""
from __future__ import annotations

import argparse
from contextlib import asynccontextmanager

from envmanger.envmanger import ensure_environment

ensure_environment("common")

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.database import init_db
from backend.routers import (
    detection, export, imports, jobs, merge, models, preprocess, projects, sam, samples, tools,
)
from backend.services.job_service import worker as job_worker
from backend.services.model_store import ensure_model_dirs
from backend.services.project_snapshot import register_project_snapshot_listeners


@asynccontextmanager
async def lifespan(app: FastAPI):
    register_project_snapshot_listeners()
    init_db()
    ensure_model_dirs()
    job_worker.start()
    yield
    job_worker.stop()


app = FastAPI(
    title="AiLabeling API",
    description="AI 标注训练软件后端服务",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(projects.router)
app.include_router(samples.router)
app.include_router(detection.router)
app.include_router(sam.router)
app.include_router(models.router)
app.include_router(export.router)
app.include_router(merge.router)
app.include_router(tools.router)
app.include_router(preprocess.router)
app.include_router(jobs.router)
app.include_router(imports.router)


@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "AiLabeling Backend"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AiLabeling 后端服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    uvicorn.run("backend.main:app", host=args.host, port=args.port, reload=args.reload)
