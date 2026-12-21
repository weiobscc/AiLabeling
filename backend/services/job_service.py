"""训练任务队列（训练池）—— 单 worker 顺序执行，避免 GPU 任务并发冲突。"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import traceback
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from backend.database import SessionLocal
from backend.models import JobModel, ProjectModel
from backend.schemas import JobCreate
from backend.services.project_service import resolve_project_root

TRAIN_JOB_TYPES = {"train_yolo", "train_paddleocr"}


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def job_to_dict(job: JobModel) -> Dict[str, Any]:
    try:
        params = json.loads(job.params_json) if job.params_json else {}
    except ValueError:
        params = {}
    return {
        "id": job.id,
        "project_id": job.project_id,
        "name": job.name or f"任务#{job.id}",
        "job_type": job.job_type,
        "dataset_path": job.dataset_path or "",
        "params": params,
        "status": job.status,
        "progress": float(job.progress or 0.0),
        "message": job.message or "",
        "output_dir": job.output_dir or "",
        "created_at": job.created_at or "",
        "updated_at": job.updated_at or "",
    }


def _require_engine_env(env_name: str, install_hint: str) -> None:
    try:
        from envmanger.envmanger import ensure_environment
        ensure_environment(env_name, auto_install=False, quiet=True)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"缺少 {env_name} 依赖环境：{exc}。请先执行：{install_hint}"
        ) from exc


def _run_yolo_train(job: JobModel, project: ProjectModel, params: Dict[str, Any]) -> str:
    _require_engine_env("others/yolo", "python -m envmanger install yolo")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "未安装 ultralytics（YOLO 训练环境）。请执行：python -m envmanger install yolo"
        ) from exc

    dataset_dir = os.path.abspath(job.dataset_path or "")
    if not os.path.isdir(dataset_dir):
        raise RuntimeError(f"数据集目录不存在：{job.dataset_path}")
    data_yaml = os.path.join(dataset_dir, "data.yaml")
    if not os.path.isfile(data_yaml):
        raise RuntimeError(f"数据集缺少 data.yaml：{dataset_dir}")

    root = resolve_project_root(project)
    run_dir = os.path.join(root, "runs", f"job_{job.id}")
    os.makedirs(run_dir, exist_ok=True)
    model_name = str(params.get("model") or "yolov8n")
    if not model_name.endswith(".pt"):
        model_name += ".pt"
    model = YOLO(model_name)
    model.train(
        data=data_yaml,
        epochs=int(params.get("epochs") or 100),
        imgsz=int(params.get("imgsz") or 640),
        batch=int(params.get("batch") or 16),
        project=run_dir,
        name="train",
        exist_ok=True,
    )
    return os.path.join(run_dir, "train")


def _run_paddleocr_train(job: JobModel, project: ProjectModel, params: Dict[str, Any]) -> str:
    _require_engine_env("others/paddleocr", "python -m envmanger install paddleocr")
    try:
        import paddleocr  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "未安装 paddleocr（PaddleOCR 训练环境）。请执行：python -m envmanger install paddleocr"
        ) from exc
    dataset_dir = os.path.abspath(job.dataset_path or "")
    if not os.path.isdir(dataset_dir):
        raise RuntimeError(f"数据集目录不存在：{job.dataset_path}")
    raise RuntimeError("PaddleOCR 训练命令适配尚未接入，当前可使用 OCR 标注与数据集导出。")


def _process_job(job_id: int) -> None:
    db = SessionLocal()
    try:
        job = db.query(JobModel).filter(JobModel.id == job_id).first()
        if job is None or job.status != "pending":
            return
        project = db.query(ProjectModel).filter(ProjectModel.id == job.project_id).first()
        if project is None:
            job.status = "failed"
            job.message = "项目不存在"
            job.updated_at = _now()
            db.commit()
            return

        try:
            params = json.loads(job.params_json) if job.params_json else {}
        except ValueError:
            params = {}

        job.status = "running"
        job.progress = 0.05
        job.message = "任务开始执行"
        job.updated_at = _now()
        db.commit()

        try:
            if job.job_type == "train_yolo":
                output_dir = _run_yolo_train(job, project, params)
            elif job.job_type == "train_paddleocr":
                output_dir = _run_paddleocr_train(job, project, params)
            else:
                raise RuntimeError(f"不支持的任务类型：{job.job_type}")
            job.status = "done"
            job.progress = 1.0
            job.output_dir = output_dir
            job.message = f"训练完成：{output_dir}"
        except Exception as exc:  # noqa: BLE001
            job.status = "failed"
            job.message = str(exc) or traceback.format_exc(limit=2)
        job.updated_at = _now()
        db.commit()
    finally:
        db.close()


class JobWorker:
    """进程内单线程任务队列。"""

    def __init__(self) -> None:
        self._q: "queue.Queue[Optional[int]]" = queue.Queue()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._requeue_pending()
        self._thread = threading.Thread(target=self._loop, name="job-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def submit(self, job_id: int) -> None:
        self._q.put(int(job_id))

    def _requeue_pending(self) -> None:
        db = SessionLocal()
        try:
            jobs = db.query(JobModel).filter(JobModel.status.in_(["pending", "running"])).all()
            for job in jobs:
                if job.status == "running":
                    job.status = "pending"
                    job.progress = 0.0
                    job.message = "重新排队"
                    job.updated_at = _now()
                self.submit(job.id)
            db.commit()
        finally:
            db.close()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if job_id is None:
                break
            try:
                _process_job(job_id)
            except Exception:  # noqa: BLE001
                traceback.print_exc()


worker = JobWorker()


def list_jobs(db: Session, project_id: int) -> List[Dict[str, Any]]:
    jobs = (
        db.query(JobModel)
        .filter(JobModel.project_id == project_id)
        .order_by(JobModel.id.desc())
        .all()
    )
    return [job_to_dict(j) for j in jobs]


def create_job(db: Session, project_id: int, body: JobCreate) -> Dict[str, Any]:
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise ValueError("项目不存在")
    if body.job_type not in TRAIN_JOB_TYPES:
        raise ValueError(f"不支持的任务类型：{body.job_type}")
    dataset_path = (body.dataset_path or "").strip()
    if not dataset_path:
        raise ValueError("请选择训练数据集目录")
    if not os.path.isdir(dataset_path):
        raise ValueError(f"数据集目录不存在：{dataset_path}")

    count = db.query(JobModel).filter(JobModel.project_id == project_id).count()
    now = _now()
    job = JobModel(
        project_id=project_id,
        name=(body.name or "").strip() or f"{body.job_type}_{count + 1}",
        job_type=body.job_type,
        dataset_path=os.path.abspath(dataset_path),
        params_json=json.dumps(body.params or {}, ensure_ascii=False),
        status="pending",
        progress=0.0,
        message="已加入训练池",
        created_at=now,
        updated_at=now,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    worker.submit(job.id)
    return job_to_dict(job)


def cancel_job(db: Session, job_id: int) -> Dict[str, Any]:
    job = db.query(JobModel).filter(JobModel.id == job_id).first()
    if not job:
        raise KeyError("任务不存在")
    if job.status == "pending":
        job.status = "cancelled"
        job.message = "已取消"
        job.updated_at = _now()
        db.commit()
        db.refresh(job)
        return job_to_dict(job)
    if job.status == "running":
        raise RuntimeError("任务正在运行，无法取消")
    return job_to_dict(job)
