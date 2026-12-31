"""训练任务队列（训练池）—— 单 worker 顺序执行，支持进度、日志与协作式取消。

任务状态统一使用 backend.services.task_status 中的约定：
pending（排队中）→ running（运行中）→ success / failed / cancelled。
运行中任务通过 threading.Event 协作式取消，在检查点退出并标记为 cancelled。
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy.orm import Session

from backend.database import SessionLocal
from backend.models import JobModel, ProjectModel, SampleModel
from backend.schemas import JobCreate
from backend.services.dataset_export import (
    export_dataset,
    export_paddleocr_dataset,
)
from backend.services.dataset_merge import merge_datasets
from backend.services.inference_engines import EngineUnavailable
from backend.services.inference_service import (
    MOCK_ENGINE,
    normalize_request,
    run_inference_sample,
)
from backend.services.preprocess_service import run_node_preprocess
from backend.services.project_service import resolve_project_root
from backend.services.task_status import (
    STATUS_CANCELLED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_RUNNING,
    STATUS_SUCCESS,
    TaskCancelled,
    normalize_status,
)

TRAIN_JOB_TYPES = {"train_yolo", "train_paddleocr"}
INFER_JOB_TYPE = "infer"
EXPORT_JOB_TYPES = {"export_dataset", "export_paddleocr"}
PREPROCESS_JOB_TYPE = "preprocess"
MERGE_JOB_TYPE = "merge_dataset"
_LOG_MAX_LINES = 300

JobCancelled = TaskCancelled


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _is_mock(params: Dict[str, Any]) -> bool:
    if bool(params.get("mock")):
        return True
    return str(params.get("mode") or "").strip().lower() == "mock"


def _load_logs(job: JobModel) -> List[str]:
    raw = getattr(job, "log_json", "") or "[]"
    try:
        logs = json.loads(raw)
    except (ValueError, TypeError):
        logs = []
    if not isinstance(logs, list):
        logs = []
    return [str(line) for line in logs if str(line).strip()]


def _load_result(job: JobModel) -> Dict[str, Any]:
    raw = getattr(job, "result_json", "") or "{}"
    try:
        result = json.loads(raw)
    except (ValueError, TypeError):
        result = {}
    return result if isinstance(result, dict) else {}


def _append_log(job: JobModel, line: str) -> None:
    line = str(line or "").strip()
    if not line:
        return
    logs = _load_logs(job)
    logs.append(f"[{time.strftime('%H:%M:%S')}] {line}")
    if len(logs) > _LOG_MAX_LINES:
        logs = logs[-_LOG_MAX_LINES:]
    job.log_json = json.dumps(logs, ensure_ascii=False)


def job_to_dict(job: JobModel) -> Dict[str, Any]:
    try:
        params = json.loads(job.params_json) if job.params_json else {}
    except ValueError:
        params = {}
    if not isinstance(params, dict):
        params = {}
    status = normalize_status(job.status)
    cancel_requested = False
    if status == STATUS_RUNNING:
        w = globals().get("worker")
        if w is not None:
            try:
                cancel_requested = bool(w.is_cancel_requested(job.id))
            except Exception:  # noqa: BLE001
                cancel_requested = False
    result = _load_result(job)
    is_mock = _is_mock(params)
    if job.job_type == INFER_JOB_TYPE:
        if result.get("engine"):
            is_mock = str(result.get("engine")) == "mock"
        else:
            req = str(params.get("engine") or MOCK_ENGINE).strip().lower()
            is_mock = req in ("", "mock")
    return {
        "id": job.id,
        "project_id": job.project_id,
        "name": job.name or f"任务#{job.id}",
        "job_type": job.job_type,
        "dataset_path": job.dataset_path or "",
        "params": params,
        "status": status,
        "progress": float(job.progress or 0.0),
        "message": job.message or "",
        "output_dir": job.output_dir or "",
        "created_at": job.created_at or "",
        "updated_at": job.updated_at or "",
        "logs": _load_logs(job),
        "mock": is_mock,
        "cancel_requested": cancel_requested,
        "result": result,
    }


def _write_state(
    db: Session,
    job: JobModel,
    *,
    status: Optional[str] = None,
    progress: Optional[float] = None,
    message: Optional[str] = None,
    log_line: Optional[str] = None,
    result: Optional[Dict[str, Any]] = None,
) -> None:
    if status is not None:
        job.status = status
    if progress is not None:
        job.progress = max(0.0, min(1.0, float(progress)))
    if message is not None:
        job.message = message
    if result is not None:
        job.result_json = json.dumps(result, ensure_ascii=False)
    if log_line:
        _append_log(job, log_line)
    job.updated_at = _now()
    db.commit()


def _require_engine_env(env_name: str, install_hint: str) -> None:
    try:
        from envmanger.envmanger import ensure_environment
        ensure_environment(env_name, auto_install=False, quiet=True)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"缺少 {env_name} 依赖环境：{exc}。请先执行：{install_hint}"
        ) from exc


def _sleep_cancellable(seconds: float, cancel_event: threading.Event) -> None:
    remaining = max(0.0, float(seconds or 0.0))
    while remaining > 0:
        if cancel_event.is_set():
            raise JobCancelled()
        step = min(0.05, remaining)
        time.sleep(step)
        remaining -= step
    if cancel_event.is_set():
        raise JobCancelled()


def _run_mock_train(
    job: JobModel,
    project: ProjectModel,
    params: Dict[str, Any],
    on_progress: Callable[[float, str, str], None],
    cancel_event: threading.Event,
) -> str:
    """模拟长任务：按步骤递增进度/日志，支持取消与失败演示。"""
    steps = max(1, min(1000, int(params.get("mock_steps") or 8)))
    interval = max(0.0, min(10.0, float(params.get("mock_interval") or 0.25)))
    if cancel_event.is_set():
        raise JobCancelled()
    task_label = "YOLO" if job.job_type == "train_yolo" else "PaddleOCR"
    for step in range(1, steps + 1):
        if cancel_event.is_set():
            raise JobCancelled()
        _sleep_cancellable(interval, cancel_event)
        progress = 0.05 + 0.90 * (step / steps)
        loss = round(max(0.02, 1.0 - 0.8 * step / steps + ((step * 37) % 10) * 0.003), 4)
        message = f"[Mock] {task_label} 训练中 {step}/{steps} epoch · loss={loss:.4f}"
        on_progress(
            progress,
            message,
            f"[Mock] {task_label} epoch {step}/{steps} loss={loss:.4f}",
        )
    if cancel_event.is_set():
        raise JobCancelled()

    root = resolve_project_root(project)
    run_dir = os.path.join(root, "runs", f"job_{job.id}", "mock")
    os.makedirs(run_dir, exist_ok=True)
    result = {
        "mock": True,
        "job_id": job.id,
        "job_type": job.job_type,
        "dataset_path": job.dataset_path,
        "params": params,
        "steps": steps,
        "finished_at": _now(),
    }
    with open(os.path.join(run_dir, "mock_result.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    return run_dir


def _run_yolo_train(
    job: JobModel,
    project: ProjectModel,
    params: Dict[str, Any],
    on_progress: Callable[[float, str, str], None],
    cancel_event: threading.Event,
) -> str:
    if cancel_event.is_set():
        raise JobCancelled()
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
    epochs = max(1, int(params.get("epochs") or 100))
    on_progress(0.05, f"加载模型 {model_name}", f"加载模型 {model_name}，数据集 {data_yaml}")
    model = YOLO(model_name)

    def _on_epoch_end(trainer) -> None:
        if cancel_event.is_set():
            raise JobCancelled()
        epoch = int(getattr(trainer, "epoch", 0) or 0) + 1
        pct = min(0.92, 0.05 + 0.87 * epoch / epochs)
        on_progress(
            pct,
            f"YOLO 训练中 epoch {epoch}/{epochs}",
            f"YOLO epoch {epoch}/{epochs} 完成",
        )

    try:
        model.add_callback("on_fit_epoch_end", _on_epoch_end)
    except Exception:  # noqa: BLE001 - 不同 ultralytics 版本回调注册方式兼容
        pass

    try:
        model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=int(params.get("imgsz") or 640),
            batch=int(params.get("batch") or 16),
            project=run_dir,
            name="train",
            exist_ok=True,
        )
    except JobCancelled:
        raise
    except Exception:
        if cancel_event.is_set():
            raise JobCancelled()
        raise
    if cancel_event.is_set():
        raise JobCancelled()
    on_progress(0.98, "YOLO 训练收尾", "YOLO 训练完成，整理输出目录")
    return os.path.join(run_dir, "train")


def _run_paddleocr_train(
    job: JobModel,
    project: ProjectModel,
    params: Dict[str, Any],
    on_progress: Callable[[float, str, str], None],
    cancel_event: threading.Event,
) -> str:
    if cancel_event.is_set():
        raise JobCancelled()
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
    raise RuntimeError(
        "PaddleOCR 训练命令适配尚未接入；可勾选「Mock 训练」模拟训练任务流程。"
    )


def _run_infer_job(
    db: Session,
    job: JobModel,
    project: ProjectModel,
    params: Dict[str, Any],
    on_progress: Callable[..., None],
    cancel_event: threading.Event,
) -> tuple:
    requested_engine = str(params.get("engine") or MOCK_ENGINE)
    meta = normalize_request(
        task=str(params.get("task") or "detect"),
        model=str(params.get("model") or ""),
        tool_id=str(params.get("tool_id") or "model_infer"),
        node_id=str(params.get("node_id") or ""),
        annotation_set_id=str(params.get("annotation_set_id") or "default"),
        engine=requested_engine,
    )
    task = meta["task"]
    model = meta["model"]
    ann_set = meta["annotation_set_id"]
    requested = meta["requested_engine"]
    image_source = str(params.get("image_source") or "original")
    sample_ids = [int(x) for x in (params.get("sample_ids") or [])]
    total = len(sample_ids)
    mock_interval = max(0.0, float(params.get("mock_interval") or 0.0))

    def _tag(res: Dict[str, Any]) -> str:
        actual = str(res.get("engine") or "")
        if actual == "mock":
            return "[Mock]"
        if actual == "yolo":
            return "[YOLO]"
        if actual == "paddleocr":
            return "[PaddleOCR]"
        if requested == "mock":
            return "[Mock]"
        if requested == "auto":
            return "[Auto]"
        return f"[{requested}]"

    result: Dict[str, Any] = {
        "engine": MOCK_ENGINE if requested == "mock" else "",
        "requested_engine": requested,
        "fallback_reason": "",
        "task": task,
        "model": model,
        "tool_id": meta["tool_id"],
        "node_id": meta["node_id"],
        "annotation_set_id": ann_set,
        "image_source": image_source,
        "total": total,
        "processed": 0,
        "failed": 0,
        "total_results": 0,
        "failed_samples": [],
    }
    start_tag = _tag(result)
    on_progress(
        0.0,
        f"{start_tag} 推理中 0/{total} · 结果 0 · 失败 0",
        f"{start_tag} 开始推理：{total} 张样本 · 任务={task} · 模型={model} · 标注集={ann_set}",
        result=dict(result),
    )
    engine_logged = False
    for sid in sample_ids:
        if cancel_event.is_set():
            raise JobCancelled()
        if mock_interval > 0:
            _sleep_cancellable(mock_interval, cancel_event)
            if cancel_event.is_set():
                raise JobCancelled()
        sample = db.query(SampleModel).filter(SampleModel.id == sid).first()
        if sample is None:
            result["processed"] += 1
            result["failed"] += 1
            if len(result["failed_samples"]) < 50:
                result["failed_samples"].append({
                    "sample_id": sid, "error": "样本不存在",
                })
            pct = result["processed"] / max(1, total)
            tag = _tag(result)
            msg = (
                f"{tag} 推理中 {result['processed']}/{total} · "
                f"结果 {result['total_results']} · 失败 {result['failed']}"
            )
            on_progress(
                pct, msg, f"{tag} 样本 #{sid} 推理失败：样本不存在",
                result=dict(result),
            )
            continue
        engine_info: Dict[str, Any] = {}
        try:
            dets = run_inference_sample(
                db,
                project,
                sample,
                tool_id=meta["tool_id"],
                node_id=meta["node_id"],
                task=task,
                model=model,
                conf=float(params.get("conf") or 0.45),
                iou=float(params.get("iou") or 0.5),
                annotation_set_id=ann_set,
                image_source=image_source,
                engine=requested,
                delete_existing=True,
                commit=False,
                strict=True,
                info=engine_info,
            )
            db.commit()
        except JobCancelled:
            db.rollback()
            raise
        except EngineUnavailable:
            # 显式引擎环境/加载失败属于任务级错误，直接失败并保留明确安装提示
            db.rollback()
            raise
        except Exception as exc:  # noqa: BLE001 - 单样本失败计入失败数并继续
            db.rollback()
            err = str(exc) or exc.__class__.__name__
            result["processed"] += 1
            result["failed"] += 1
            if len(result["failed_samples"]) < 50:
                result["failed_samples"].append({
                    "sample_id": sid,
                    "path": getattr(sample, "path", ""),
                    "error": err,
                })
            pct = result["processed"] / max(1, total)
            tag = _tag(result)
            msg = (
                f"{tag} 推理中 {result['processed']}/{total} · "
                f"结果 {result['total_results']} · 失败 {result['failed']}"
            )
            on_progress(
                pct, msg, f"{tag} 样本 #{sid} 推理失败：{err}",
                result=dict(result),
            )
            continue
        if engine_info:
            new_engine = str(engine_info.get("engine") or "")
            new_fallback = str(engine_info.get("fallback_reason") or "")
            if new_engine:
                result["engine"] = new_engine
            if new_fallback:
                result["fallback_reason"] = new_fallback
        result["processed"] += 1
        result["total_results"] += len(dets)
        pct = result["processed"] / max(1, total)
        tag = _tag(result)
        extra_log = ""
        if not engine_logged:
            engine_logged = True
            if result.get("fallback_reason"):
                extra_log = f"{tag} 真实引擎不可用，已回退 Mock：{result['fallback_reason']}；"
            else:
                extra_log = f"{tag} 引擎就绪：engine={result.get('engine') or requested} model={model}；"
        msg = (
            f"{tag} 推理中 {result['processed']}/{total} · "
            f"结果 {result['total_results']} · 失败 {result['failed']}"
        )
        on_progress(
            pct, msg, f"{extra_log}{tag} 样本 #{sid} 完成：{len(dets)} 条结果",
            result=dict(result),
        )
    if cancel_event.is_set():
        raise JobCancelled()
    return "", result


def _run_export_job(
    db: Session,
    job: JobModel,
    project: ProjectModel,
    params: Dict[str, Any],
    on_progress: Callable[..., None],
    cancel_event: threading.Event,
) -> tuple:
    node_id = str(params.get("node_id") or "")
    source_set_ids = [
        str(x) for x in (params.get("source_set_ids") or []) if str(x).strip()
    ]
    merge_sources = bool(params.get("merge_sources", False))
    image_source = str(params.get("image_source") or "original")
    mock_interval = max(0.0, float(params.get("mock_interval") or 0.0))

    def _progress(pct: float, message: str, log_line: str = "") -> None:
        on_progress(pct, message, log_line)
        if mock_interval > 0:
            _sleep_cancellable(mock_interval, cancel_event)

    if job.job_type == "export_paddleocr":
        result = export_paddleocr_dataset(
            db,
            project,
            mode=str(params.get("mode") or "det"),
            output_dir=str(params.get("output_dir") or ""),
            include_auto=bool(params.get("include_auto", False)),
            copy_images=bool(params.get("copy_images", True)),
            node_id=node_id,
            source_set_ids=source_set_ids,
            merge_sources=merge_sources,
            image_source=image_source,
            on_progress=_progress,
            cancel_event=cancel_event,
        )
    else:
        result = export_dataset(
            db,
            project,
            fmt=str(params.get("format") or "yolo_det"),
            output_dir=str(params.get("output_dir") or ""),
            include_auto=bool(params.get("include_auto", False)),
            copy_images=bool(params.get("copy_images", True)),
            image_source=image_source,
            val_ratio=float(params.get("val_ratio", 0.2) or 0.0),
            test_ratio=float(params.get("test_ratio", 0.0) or 0.0),
            seed=int(params.get("seed", 42) or 0),
            generate_configs=bool(params.get("generate_configs", False)),
            node_id=node_id,
            source_set_ids=source_set_ids,
            merge_sources=merge_sources,
            on_progress=_progress,
            cancel_event=cancel_event,
        )
    return str(result.get("output_dir") or ""), result


def _run_merge_job(
    db: Session,
    job: JobModel,
    project: ProjectModel,
    params: Dict[str, Any],
    on_progress: Callable[..., None],
    cancel_event: threading.Event,
) -> tuple:
    mock_interval = max(0.0, float(params.get("mock_interval") or 0.0))

    def _progress(pct: float, message: str, log_line: str = "") -> None:
        on_progress(pct, message, log_line)
        if mock_interval > 0:
            _sleep_cancellable(mock_interval, cancel_event)

    result = merge_datasets(
        project,
        dataset_paths=list(params.get("dataset_paths") or []),
        output_dir=str(params.get("output_dir") or ""),
        copy_images=bool(params.get("copy_images", True)),
        class_strategy=str(params.get("class_strategy") or "union"),
        conflict_policy=str(params.get("conflict_policy") or "rename"),
        split_policy=str(params.get("split_policy") or "keep"),
        val_ratio=float(params.get("val_ratio", 0.2) or 0.0),
        test_ratio=float(params.get("test_ratio", 0.0) or 0.0),
        seed=int(params.get("seed", 42) or 0),
        on_progress=_progress,
        cancel_event=cancel_event,
    )
    return str(result.get("output_dir") or ""), result


def _run_preprocess_job(
    db: Session,
    job: JobModel,
    project: ProjectModel,
    params: Dict[str, Any],
    on_progress: Callable[..., None],
    cancel_event: threading.Event,
) -> tuple:
    node_id = str(params.get("node_id") or "").strip()
    raw_ids = params.get("sample_ids")
    sample_ids = [int(x) for x in raw_ids] if raw_ids else None
    use_cache = bool(params.get("use_cache", True))
    mock_interval = max(0.0, float(params.get("mock_interval") or 0.0))
    if sample_ids:
        total = len(sample_ids)
    else:
        total = db.query(SampleModel).filter(
            SampleModel.project_id == project.id
        ).count()
    state: Dict[str, Any] = {
        "node_id": node_id,
        "chain_hash": "",
        "ops": [],
        "total": int(total),
        "processed": 0,
        "failed": 0,
        "cached": 0,
    }
    on_progress(
        0.0,
        f"预处理中：0/{total}",
        f"开始生成节点上游预处理链（节点 {node_id or '-'}，共 {total} 张，缓存复用={use_cache}）",
        result=dict(state),
    )
    if mock_interval > 0:
        _sleep_cancellable(mock_interval, cancel_event)

    def _progress(done: int, all_count: int, sample, info, error: str) -> None:
        state["total"] = int(all_count)
        state["processed"] = int(done)
        if info is not None:
            if info.get("cached"):
                state["cached"] = int(state.get("cached") or 0) + 1
            detail = "缓存命中" if info.get("cached") else "已生成"
            msg = f"预处理中：{done}/{all_count} · {detail}"
            log = f"样本 #{sample.id} 预处理完成（{detail}）"
        else:
            state["failed"] = int(state.get("failed") or 0) + 1
            msg = f"预处理中：{done}/{all_count} · 跳过（{error}）"
            log = f"样本 #{sample.id} 跳过：{error or '未知原因'}"
        on_progress(
            done / max(1, all_count), msg, log, result=dict(state)
        )
        if mock_interval > 0:
            _sleep_cancellable(mock_interval, cancel_event)

    def _cancel_check() -> None:
        if cancel_event.is_set():
            raise TaskCancelled()

    report = run_node_preprocess(
        db,
        project.id,
        node_id=node_id,
        sample_ids=sample_ids,
        include_self=True,
        use_cache=use_cache,
        on_progress=_progress,
        cancel_check=_cancel_check,
    )
    state["chain_hash"] = report.get("chain_hash", "")
    state["ops"] = list(report.get("ops") or [])
    state["generated"] = len(report.get("results") or [])
    return "", state


def _process_job(job_id: int, cancel_event: Optional[threading.Event] = None) -> None:
    db = SessionLocal()
    try:
        job = db.query(JobModel).filter(JobModel.id == job_id).first()
        if job is None or normalize_status(job.status) != STATUS_PENDING:
            return
        event = cancel_event or threading.Event()
        project = db.query(ProjectModel).filter(ProjectModel.id == job.project_id).first()
        if project is None:
            _write_state(
                db, job,
                status=STATUS_FAILED, message="项目不存在", log_line="任务失败：项目不存在",
            )
            return

        try:
            params = json.loads(job.params_json) if job.params_json else {}
        except ValueError:
            params = {}
        if not isinstance(params, dict):
            params = {}
        mock = _is_mock(params)
        tag = " [Mock]" if mock else ""
        _write_state(
            db, job,
            status=STATUS_RUNNING,
            progress=0.0,
            message=f"任务开始执行{tag}",
            log_line=f"任务开始执行（{job.job_type}{tag}）",
        )

        def on_progress(
            progress: float,
            message: str,
            log_line: str = "",
            result: Optional[Dict[str, Any]] = None,
        ) -> None:
            if event.is_set():
                return
            _write_state(
                db, job,
                progress=progress,
                message=message,
                log_line=log_line or None,
                result=result,
            )

        result_payload: Optional[Dict[str, Any]] = None
        try:
            if job.job_type == INFER_JOB_TYPE:
                output_dir, result_payload = _run_infer_job(
                    db, job, project, params, on_progress, event
                )
            elif job.job_type in EXPORT_JOB_TYPES:
                output_dir, result_payload = _run_export_job(
                    db, job, project, params, on_progress, event
                )
            elif job.job_type == PREPROCESS_JOB_TYPE:
                output_dir, result_payload = _run_preprocess_job(
                    db, job, project, params, on_progress, event
                )
            elif job.job_type == MERGE_JOB_TYPE:
                output_dir, result_payload = _run_merge_job(
                    db, job, project, params, on_progress, event
                )
            elif mock:
                output_dir = _run_mock_train(job, project, params, on_progress, event)
            elif job.job_type == "train_yolo":
                output_dir = _run_yolo_train(job, project, params, on_progress, event)
            elif job.job_type == "train_paddleocr":
                output_dir = _run_paddleocr_train(job, project, params, on_progress, event)
            else:
                raise RuntimeError(f"不支持的任务类型：{job.job_type}")
            if event.is_set():
                raise JobCancelled()
            job.output_dir = output_dir
            if job.job_type == INFER_JOB_TYPE:
                res = result_payload or _load_result(job)
                actual = str(res.get("engine") or "mock")
                tag = (
                    "[Mock]" if actual == "mock"
                    else "[YOLO]" if actual == "yolo"
                    else "[PaddleOCR]" if actual == "paddleocr"
                    else f"[{actual}]"
                )
                summary = (
                    f"{tag} 推理完成：已处理 {res.get('processed', 0)}/{res.get('total', 0)}"
                    f" · 结果 {res.get('total_results', 0)} 条"
                )
                if res.get("failed"):
                    summary += f" · 失败 {res['failed']}"
                if res.get("fallback_reason"):
                    summary += f" · 已回退 Mock（{res['fallback_reason']}）"
                _write_state(
                    db, job,
                    status=STATUS_SUCCESS,
                    progress=1.0,
                    message=summary,
                    log_line=summary,
                    result=res,
                )
            elif job.job_type in EXPORT_JOB_TYPES:
                res = result_payload or _load_result(job)
                summary = (
                    f"导出完成：{res.get('output_dir', '')}"
                    f" · 图片 {res.get('exported_images', 0)}"
                    f" · 标注 {res.get('total_boxes', 0)}"
                )
                _write_state(
                    db, job,
                    status=STATUS_SUCCESS,
                    progress=1.0,
                    message=summary,
                    log_line=summary,
                    result=res,
                )
            elif job.job_type == PREPROCESS_JOB_TYPE:
                res = result_payload or _load_result(job)
                summary = (
                    f"预处理完成：{res.get('processed', 0)}/{res.get('total', 0)}"
                    f" · 节点 {res.get('node_id', '')}"
                    f"（缓存命中 {res.get('cached', 0)}）"
                )
                _write_state(
                    db, job,
                    status=STATUS_SUCCESS,
                    progress=1.0,
                    message=summary,
                    log_line=summary,
                    result=res,
                )
            elif job.job_type == MERGE_JOB_TYPE:
                res = result_payload or _load_result(job)
                summary = (
                    f"数据集合并完成：{res.get('output_dir', '')}"
                    f" · 图片 {res.get('exported_images', 0)}"
                    f" · 标注 {res.get('total_boxes', 0)}"
                )
                _write_state(
                    db, job,
                    status=STATUS_SUCCESS,
                    progress=1.0,
                    message=summary,
                    log_line=summary,
                    result=res,
                )
            else:
                _write_state(
                    db, job,
                    status=STATUS_SUCCESS,
                    progress=1.0,
                    message=f"{'[Mock] ' if mock else ''}训练完成：{output_dir}",
                    log_line=f"训练完成：{output_dir}",
                )
        except JobCancelled:
            res = _load_result(job)
            msg = "已取消"
            if job.job_type in (
                INFER_JOB_TYPE, PREPROCESS_JOB_TYPE, *EXPORT_JOB_TYPES,
                MERGE_JOB_TYPE,
            ):
                if res.get("total") is not None:
                    msg = (
                        f"已取消（已处理 {res.get('processed', 0)}/"
                        f"{res.get('total', 0)}）"
                    )
                if job.job_type in (*EXPORT_JOB_TYPES, MERGE_JOB_TYPE):
                    msg += "；部分文件可能保留，重跑将覆盖目标目录"
            _write_state(
                db, job,
                status=STATUS_CANCELLED,
                message=msg,
                log_line="检测到取消请求，任务已停止",
            )
        except Exception as exc:  # noqa: BLE001
            err = str(exc) or exc.__class__.__name__
            tb = traceback.format_exc(limit=4)
            _write_state(
                db, job,
                status=STATUS_FAILED,
                message=err,
                log_line=f"任务失败：{err}",
            )
            _append_log(job, tb)
            job.updated_at = _now()
            db.commit()
    finally:
        db.close()


class JobWorker:
    """进程内单线程任务队列（带运行中取消事件）。"""

    def __init__(self) -> None:
        self._q: "queue.Queue[Optional[int]]" = queue.Queue()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._cancel_events: Dict[int, threading.Event] = {}

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._requeue_pending()
        self._thread = threading.Thread(target=self._loop, name="job-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            for event in self._cancel_events.values():
                event.set()
        self._q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def submit(self, job_id: int) -> None:
        self._q.put(int(job_id))

    def begin_job(self, job_id: int) -> threading.Event:
        with self._lock:
            event = self._cancel_events.get(job_id)
            if event is None:
                event = threading.Event()
                self._cancel_events[job_id] = event
            return event

    def finish_job(self, job_id: int) -> None:
        with self._lock:
            self._cancel_events.pop(job_id, None)

    def request_cancel(self, job_id: int) -> bool:
        with self._lock:
            event = self._cancel_events.get(job_id)
            if event is None:
                event = threading.Event()
                self._cancel_events[job_id] = event
            event.set()
            return True

    def is_cancel_requested(self, job_id: int) -> bool:
        with self._lock:
            event = self._cancel_events.get(job_id)
            return bool(event and event.is_set())

    def _requeue_pending(self) -> None:
        db = SessionLocal()
        try:
            jobs = db.query(JobModel).filter(JobModel.status.in_([STATUS_PENDING, STATUS_RUNNING])).all()
            for job in jobs:
                if normalize_status(job.status) == STATUS_RUNNING:
                    job.status = STATUS_PENDING
                    job.progress = 0.0
                    job.message = "重新排队"
                    _append_log(job, "服务重启，任务重新排队")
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
            event = self.begin_job(job_id)
            try:
                _process_job(job_id, event)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            finally:
                self.finish_job(job_id)


worker = JobWorker()


def list_jobs(
    db: Session,
    project_id: int,
    *,
    job_types: Optional[set] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    q = db.query(JobModel).filter(JobModel.project_id == project_id)
    if job_types:
        q = q.filter(JobModel.job_type.in_(list(job_types)))
    q = q.order_by(JobModel.id.desc())
    if limit is not None:
        q = q.limit(int(limit))
    return [job_to_dict(j) for j in q.all()]


def get_job(db: Session, job_id: int) -> Dict[str, Any]:
    job = db.query(JobModel).filter(JobModel.id == job_id).first()
    if not job:
        raise KeyError("任务不存在")
    return job_to_dict(job)


def create_inference_job(
    db: Session,
    project_id: int,
    params: Dict[str, Any],
    name: str = "",
) -> Dict[str, Any]:
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise ValueError("项目不存在")
    payload = dict(params or {})
    requested_engine = str(payload.get("engine") or MOCK_ENGINE).strip().lower() or MOCK_ENGINE
    payload["engine"] = requested_engine
    payload["mock"] = requested_engine == MOCK_ENGINE
    return _create_task_job(
        db, project_id, INFER_JOB_TYPE, payload,
        name=name, default_name="推理任务", initial_message="已加入推理队列",
    )


def _create_task_job(
    db: Session,
    project_id: int,
    job_type: str,
    params: Dict[str, Any],
    *,
    name: str = "",
    default_name: str = "",
    initial_message: str = "已加入任务队列",
) -> Dict[str, Any]:
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise ValueError("项目不存在")
    count = db.query(JobModel).filter(
        JobModel.project_id == project_id,
        JobModel.job_type == job_type,
    ).count()
    now = _now()
    job = JobModel(
        project_id=project_id,
        name=(name or "").strip() or f"{default_name or job_type}#{count + 1}",
        job_type=job_type,
        dataset_path="",
        params_json=json.dumps(dict(params or {}), ensure_ascii=False),
        status=STATUS_PENDING,
        progress=0.0,
        message=initial_message,
        log_json=json.dumps([initial_message], ensure_ascii=False),
        result_json="{}",
        created_at=now,
        updated_at=now,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    worker.submit(job.id)
    return job_to_dict(job)


def create_export_job(
    db: Session,
    project_id: int,
    job_type: str,
    params: Dict[str, Any],
    name: str = "",
) -> Dict[str, Any]:
    if job_type not in EXPORT_JOB_TYPES:
        raise ValueError(f"不支持的导出任务类型：{job_type}")
    return _create_task_job(
        db, project_id, job_type, dict(params or {}),
        name=name, default_name="导出任务", initial_message="已加入导出队列",
    )


def create_preprocess_job(
    db: Session,
    project_id: int,
    params: Dict[str, Any],
    name: str = "",
) -> Dict[str, Any]:
    return _create_task_job(
        db, project_id, PREPROCESS_JOB_TYPE, dict(params or {}),
        name=name, default_name="预处理任务", initial_message="已加入预处理队列",
    )


def create_merge_job(
    db: Session,
    project_id: int,
    params: Dict[str, Any],
    name: str = "",
) -> Dict[str, Any]:
    return _create_task_job(
        db, project_id, MERGE_JOB_TYPE, dict(params or {}),
        name=name, default_name="合并任务", initial_message="已加入合并队列",
    )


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
    params = dict(body.params or {})
    job = JobModel(
        project_id=project_id,
        name=(body.name or "").strip() or f"{body.job_type}_{count + 1}",
        job_type=body.job_type,
        dataset_path=os.path.abspath(dataset_path),
        params_json=json.dumps(params, ensure_ascii=False),
        status=STATUS_PENDING,
        progress=0.0,
        message="已加入训练池",
        log_json=json.dumps(["已加入训练池"], ensure_ascii=False),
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
    status = normalize_status(job.status)
    if status == STATUS_PENDING:
        job.status = STATUS_CANCELLED
        job.message = "已取消（未开始）"
        _append_log(job, "任务在排队阶段被取消")
        job.updated_at = _now()
        db.commit()
        db.refresh(job)
        return job_to_dict(job)
    if status == STATUS_RUNNING:
        worker.request_cancel(job.id)
        job.message = "已请求取消，正在停止…"
        _append_log(job, "收到取消请求，等待任务在检查点停止")
        job.updated_at = _now()
        db.commit()
        db.refresh(job)
        data = job_to_dict(job)
        data["cancel_requested"] = True
        return data
    return job_to_dict(job)
