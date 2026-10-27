"""AiLabeling Backend —— FastAPI + SQLite 后端入口。

启动方式：
    uvicorn backend.main:app --host 127.0.0.1 --port 8100 --reload
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.database import init_db
from backend.routers import detection, export, projects, samples, tools


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="AiLabeling API",
    description="AI 标注训练软件后端服务",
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

app.include_router(projects.router)
app.include_router(samples.router)
app.include_router(detection.router)
app.include_router(export.router)
app.include_router(tools.router)


@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "AiLabeling Backend"}