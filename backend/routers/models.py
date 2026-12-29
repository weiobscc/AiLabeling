"""统一模型下载中心 API：模型目录、魔搭/HuggingFace 一键下载、进度与取消。"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.schemas import ModelDownloadRequest
from backend.services import model_hub

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("/catalog")
def get_model_catalog():
    return model_hub.list_catalog()


@router.post("/download")
def start_model_download(body: ModelDownloadRequest):
    try:
        return model_hub.start_download(
            model_id=body.model_id,
            source=body.source,
            repo=body.repo,
            file=body.file,
            url=body.url,
            category=body.category,
            filename=body.filename,
            overwrite=bool(body.overwrite),
            token=body.token,
            endpoint=body.endpoint,
        )
    except (ValueError, KeyError, FileExistsError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/downloads")
def list_model_downloads(limit: int = Query(50, ge=1, le=200)):
    return model_hub.list_jobs(limit)


@router.get("/downloads/{job_id}")
def get_model_download(job_id: str):
    job = model_hub.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="下载任务不存在")
    return job


@router.post("/downloads/{job_id}/cancel")
def cancel_model_download(job_id: str):
    try:
        return model_hub.cancel_download(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/file")
def delete_model_file(
    category: str = Query(...),
    filename: str = Query(...),
):
    try:
        model_hub.delete_model_file(category, filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"deleted": True, "category": category, "filename": filename}
