"""统一模型下载中心：支持魔搭 ModelScope / HuggingFace / 镜像 / 官方直链。

模型统一保存到 backend/model_zoo/<category>/；下载任务由后台线程执行，
提供进度查询与取消，后续真实推理引擎从同一目录加载权重。
"""
from __future__ import annotations

import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import httpx

from backend.services.model_store import (
    MODEL_CATEGORIES,
    ensure_model_dirs,
    model_info,
    model_path,
)

MODEL_SOURCES: List[Dict[str, str]] = [
    {"id": "modelscope", "label": "魔搭 ModelScope"},
    {"id": "huggingface", "label": "HuggingFace"},
    {"id": "hf_mirror", "label": "HuggingFace 镜像"},
    {"id": "url", "label": "官方直链"},
]

PRESET_MODELS: List[Dict[str, Any]] = [
    {
        "id": "sam2_tiny",
        "category": "sam",
        "label": "SAM 2.1 Tiny",
        "filename": "sam2.1_hiera_tiny.pt",
        "description": "极速轻量权重，适合 CPU / 低显存交互分割",
        "size_hint": "约 150 MB",
        "default_source": "modelscope",
        "sources": {
            "modelscope": {
                "repo": "yatengLG/ISAT_with_segment_anything_checkpoints",
                "file": "checkpoints/sam2.1_hiera_tiny.pt",
            },
            "huggingface": {
                "repo": "facebook/sam2.1-hiera-tiny",
                "file": "sam2.1_hiera_tiny.pt",
            },
            "hf_mirror": {
                "repo": "facebook/sam2.1-hiera-tiny",
                "file": "sam2.1_hiera_tiny.pt",
            },
            "url": {
                "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
            },
        },
    },
    {
        "id": "sam2_small",
        "category": "sam",
        "label": "SAM 2.1 Small",
        "filename": "sam2.1_hiera_small.pt",
        "description": "速度与精度均衡",
        "size_hint": "约 185 MB",
        "default_source": "modelscope",
        "sources": {
            "modelscope": {
                "repo": "yatengLG/ISAT_with_segment_anything_checkpoints",
                "file": "checkpoints/sam2.1_hiera_small.pt",
            },
            "huggingface": {
                "repo": "facebook/sam2.1-hiera-small",
                "file": "sam2.1_hiera_small.pt",
            },
            "hf_mirror": {
                "repo": "facebook/sam2.1-hiera-small",
                "file": "sam2.1_hiera_small.pt",
            },
            "url": {
                "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
            },
        },
    },
    {
        "id": "sam2_base_plus",
        "category": "sam",
        "label": "SAM 2.1 Base+",
        "filename": "sam2.1_hiera_base_plus.pt",
        "description": "更高精度，适合复杂轮廓",
        "size_hint": "约 325 MB",
        "default_source": "modelscope",
        "sources": {
            "modelscope": {
                "repo": "yatengLG/ISAT_with_segment_anything_checkpoints",
                "file": "checkpoints/sam2.1_hiera_base_plus.pt",
            },
            "huggingface": {
                "repo": "facebook/sam2.1-hiera-base-plus",
                "file": "sam2.1_hiera_base_plus.pt",
            },
            "hf_mirror": {
                "repo": "facebook/sam2.1-hiera-base-plus",
                "file": "sam2.1_hiera_base_plus.pt",
            },
            "url": {
                "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
            },
        },
    },
    {
        "id": "sam2_large",
        "category": "sam",
        "label": "SAM 2.1 Large",
        "filename": "sam2.1_hiera_large.pt",
        "description": "最高精度，显存与磁盘占用较大",
        "size_hint": "约 900 MB",
        "default_source": "modelscope",
        "sources": {
            "modelscope": {
                "repo": "yatengLG/ISAT_with_segment_anything_checkpoints",
                "file": "checkpoints/sam2.1_hiera_large.pt",
            },
            "huggingface": {
                "repo": "facebook/sam2.1-hiera-large",
                "file": "sam2.1_hiera_large.pt",
            },
            "hf_mirror": {
                "repo": "facebook/sam2.1-hiera-large",
                "file": "sam2.1_hiera_large.pt",
            },
            "url": {
                "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
            },
        },
    },
]

_PRESET_MAP: Dict[str, Dict[str, Any]] = {m["id"]: m for m in PRESET_MODELS}

_ACTIVE_STATUSES = ("pending", "running", "cancelling")
_jobs: Dict[str, Dict[str, Any]] = {}
_cancel_events: Dict[str, threading.Event] = {}
_jobs_lock = threading.Lock()


class _DownloadCancelled(Exception):
    pass


def _find_preset(model_id: str) -> Optional[Dict[str, Any]]:
    return _PRESET_MAP.get((model_id or "").strip())


def list_catalog() -> Dict[str, Any]:
    ensure_model_dirs()
    models: List[Dict[str, Any]] = []
    for entry in PRESET_MODELS:
        info = model_info(entry["category"], entry["filename"])
        models.append({
            "id": entry["id"],
            "category": entry["category"],
            "label": entry["label"],
            "filename": entry["filename"],
            "description": entry.get("description", ""),
            "size_hint": entry.get("size_hint", ""),
            "default_source": entry.get("default_source", "modelscope"),
            "sources": entry.get("sources", {}),
            "installed": bool(info["installed"]),
            "path": str(info["path"]),
        })
    return {
        "model_root": str(ensure_model_dirs()),
        "categories": list(MODEL_CATEGORIES),
        "sources": MODEL_SOURCES,
        "models": models,
    }


def build_download_url(
    source: str,
    repo: str = "",
    file: str = "",
    url: str = "",
    endpoint: str = "",
) -> str:
    src = (source or "").strip().lower()
    if src == "url":
        target = (url or "").strip()
        if not target.lower().startswith(("http://", "https://")):
            raise ValueError("直链下载需要提供 http(s):// 开头的 URL")
        return target
    repo = (repo or "").strip().strip("/")
    file = (file or "").strip().lstrip("/")
    if src == "modelscope":
        if not repo or not file:
            raise ValueError("魔搭下载需要填写仓库 ID 与文件路径")
        base = (endpoint or "").strip().rstrip("/") or "https://modelscope.cn"
        return (
            f"{base}/api/v1/models/{repo}/repo"
            f"?Revision=master&FilePath={quote(file, safe='/')}"
        )
    if src in ("huggingface", "hf_mirror"):
        if not repo or not file:
            raise ValueError("HuggingFace 下载需要填写仓库 ID 与文件路径")
        if endpoint.strip():
            base = endpoint.strip().rstrip("/")
        elif src == "hf_mirror":
            base = "https://hf-mirror.com"
        else:
            base = (
                os.environ.get("AILABELING_HF_ENDPOINT", "").strip().rstrip("/")
                or "https://huggingface.co"
            )
        return f"{base}/{repo}/resolve/main/{quote(file, safe='/')}"
    raise ValueError(f"未知下载源：{source}")


def _update_job(job_id: str, **fields: Any) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None:
            job.update(fields)


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        return dict(job) if job is not None else None


def list_jobs(limit: int = 50) -> List[Dict[str, Any]]:
    with _jobs_lock:
        jobs = sorted(_jobs.values(), key=lambda j: j.get("created_at", 0.0), reverse=True)
        return [dict(j) for j in jobs[:max(1, int(limit))]]


def _worker(
    job_id: str,
    url: str,
    target: Path,
    token: str,
    cancel_event: threading.Event,
) -> None:
    part = target.with_name(target.name + ".part")
    _update_job(job_id, status="running", message="开始下载")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": "AiLabeling-ModelHub/1.0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        timeout = httpx.Timeout(30.0, connect=30.0, read=120.0, write=30.0, pool=30.0)
        downloaded = 0
        total = 0
        with httpx.Client(follow_redirects=True, timeout=timeout, trust_env=False) as client:
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                total = int(resp.headers.get("content-length") or 0)
                _update_job(job_id, total=total, message="下载中")
                with open(part, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=256 * 1024):
                        if cancel_event.is_set():
                            raise _DownloadCancelled()
                        if not chunk:
                            continue
                        fh.write(chunk)
                        downloaded += len(chunk)
                        progress = (downloaded / total * 100.0) if total > 0 else 0.0
                        _update_job(
                            job_id, downloaded=downloaded,
                            progress=round(progress, 1),
                        )
        if cancel_event.is_set():
            raise _DownloadCancelled()
        if downloaded <= 0:
            raise RuntimeError("下载内容为空")
        os.replace(part, target)
        _update_job(
            job_id,
            status="success",
            progress=100.0,
            downloaded=downloaded,
            total=total or downloaded,
            message="下载完成",
            finished_at=time.time(),
        )
    except _DownloadCancelled:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        _update_job(
            job_id, status="cancelled", message="已取消",
            finished_at=time.time(),
        )
    except Exception as exc:  # noqa: BLE001
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        _update_job(
            job_id,
            status="failed",
            error=str(exc),
            message=f"下载失败：{exc}",
            finished_at=time.time(),
        )
    finally:
        with _jobs_lock:
            _cancel_events.pop(job_id, None)


def start_download(
    model_id: str = "",
    source: str = "",
    repo: str = "",
    file: str = "",
    url: str = "",
    category: str = "sam",
    filename: str = "",
    overwrite: bool = False,
    token: str = "",
    endpoint: str = "",
) -> Dict[str, Any]:
    preset = None
    mid = (model_id or "").strip()
    if mid:
        preset = _find_preset(mid)
        if preset is None:
            raise ValueError(f"未知模型：{mid}")
        category = str(preset["category"])
        filename = str(preset["filename"])
        source = (source or preset.get("default_source") or "modelscope").strip().lower()
        cfg = (preset.get("sources") or {}).get(source) or {}
        repo = (repo or cfg.get("repo") or "").strip()
        file = (file or cfg.get("file") or "").strip()
        url = (url or cfg.get("url") or "").strip()
    else:
        source = (source or "url").strip().lower()
        repo = (repo or "").strip()
        file = (file or "").strip()
        url = (url or "").strip()
        category = (category or "sam").strip()
        filename = (filename or "").strip()

    if category not in MODEL_CATEGORIES:
        raise ValueError(f"未知模型分类：{category}")
    if not filename:
        raw = url or file or repo
        filename = os.path.basename(raw.split("?")[0].replace("\\", "/")) or (
            f"model_{uuid.uuid4().hex[:6]}.bin"
        )
    filename = Path(filename.replace("\\", "/")).name
    if not filename or filename in (".", ".."):
        raise ValueError("无效的模型文件名")

    dl_url = build_download_url(source, repo=repo, file=file, url=url, endpoint=endpoint)
    target = model_path(category, filename)

    with _jobs_lock:
        for job in _jobs.values():
            if (
                job.get("category") == category
                and job.get("filename") == filename
                and job.get("status") in _ACTIVE_STATUSES
            ):
                return dict(job)

    if target.exists() and not overwrite:
        raise FileExistsError(f"模型已存在：{target}（如需覆盖请启用覆盖选项）")

    with _jobs_lock:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "model_id": mid,
            "category": category,
            "filename": filename,
            "source": source,
            "repo": repo,
            "file": file,
            "url": dl_url,
            "target": str(target),
            "status": "pending",
            "progress": 0.0,
            "downloaded": 0,
            "total": 0,
            "message": "等待下载",
            "error": "",
            "created_at": time.time(),
            "finished_at": 0.0,
        }
        _jobs[job_id] = job
        ev = threading.Event()
        _cancel_events[job_id] = ev

    thread = threading.Thread(
        target=_worker,
        args=(job_id, dl_url, target, token, ev),
        daemon=True,
        name=f"model-download-{job_id}",
    )
    thread.start()
    return get_job(job_id) or job


def cancel_download(job_id: str) -> Dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise KeyError(f"下载任务不存在：{job_id}")
        if job.get("status") in ("pending", "running"):
            job["status"] = "cancelling"
            job["message"] = "正在取消…"
            ev = _cancel_events.get(job_id)
            if ev is not None:
                ev.set()
        return dict(job)


def delete_model_file(category: str, filename: str) -> bool:
    if category not in MODEL_CATEGORIES:
        raise ValueError(f"未知模型分类：{category}")
    name = Path((filename or "").replace("\\", "/")).name
    if not name or name in (".", ".."):
        raise ValueError("无效的模型文件名")
    path = model_path(category, name)
    if not path.is_file():
        raise FileNotFoundError(f"模型文件不存在：{name}")
    path.unlink()
    return True
