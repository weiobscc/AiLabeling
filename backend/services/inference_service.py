"""模型推理服务 —— 同步接口与后台任务共用。

引擎执行统一委托给 `inference_engines`（Mock / YOLO / PaddleOCR）；
本模块负责请求规范化、图像/预处理链源选择、结果坐标映射回原图与标注入库。
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from backend.models import AnnotationModel, ProjectModel, SampleModel, new_ann_id
from backend.schemas import DetectionResult
from backend.services.inference_engines import (
    MOCK_ENGINE,
    EngineUnavailable,
    get_engine,
    resolve_engine,
)
from backend.services.pipeline_service import upstream_preprocess_ops
from backend.services.preprocess_service import (
    apply_affine_point,
    ensure_derived,
    invert_affine,
)
from backend.tools_registry import INFERENCE_TASKS, inference_default_model


def _normalize_engine(value: str) -> str:
    key = str(value or MOCK_ENGINE).strip().lower() or MOCK_ENGINE
    if key not in ("auto", "mock", "yolo", "paddleocr"):
        raise ValueError(f"未知推理引擎：{value}")
    return key


def _bbox_of(points: List[List[float]]) -> List[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _clamp_pt(pt, w: int, h: int) -> List[float]:
    return [
        max(0.0, min(float(w), float(pt[0]))),
        max(0.0, min(float(h), float(pt[1]))),
    ]


def _map_result_to_original(
    d: DetectionResult, inv, orig_w: int, orig_h: int
) -> DetectionResult:
    """把预处理图坐标系下的推理结果映射回原图坐标系（标注真值始终为原图坐标）。"""
    if d.ann_type == "cls" or not inv:
        return d
    if d.ann_type == "rect":
        x1, y1, x2, y2 = d.bbox[:4]
        corners = [
            _clamp_pt(apply_affine_point(inv, p), orig_w, orig_h)
            for p in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        ]
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        bbox = [min(xs), min(ys), max(xs), max(ys)]
        return DetectionResult(
            label=d.label, bbox=bbox, confidence=d.confidence,
            coords=bbox, ann_type=d.ann_type, text=d.text, meta=dict(d.meta or {}),
        )
    coords = d.coords if d.coords is not None else d.bbox
    if not coords or not isinstance(coords[0], (list, tuple)):
        return d
    mapped = [
        _clamp_pt(apply_affine_point(inv, p), orig_w, orig_h)
        for p in coords if isinstance(p, (list, tuple)) and len(p) >= 2
    ]
    if not mapped:
        return d
    bbox = _bbox_of(mapped)
    return DetectionResult(
        label=d.label, bbox=bbox, confidence=d.confidence,
        coords=mapped, ann_type=d.ann_type, text=d.text, meta=dict(d.meta or {}),
    )


def normalize_request(
    *,
    task: str,
    model: str,
    tool_id: str,
    node_id: str,
    annotation_set_id: str = "default",
    engine: str = "mock",
) -> Dict[str, str]:
    task_key = (task or "detect").strip() or "detect"
    if task_key not in INFERENCE_TASKS:
        raise ValueError(f"未知推理任务：{task_key}")
    model_name = (model or "").strip() or inference_default_model(task_key)
    tool = (tool_id or "model_infer").strip() or "model_infer"
    node = (node_id or "").strip() or "default"
    ann_set = str(annotation_set_id or "default").strip() or "default"
    requested_engine = _normalize_engine(engine)
    resolved_engine = resolve_engine(requested_engine, task_key)
    return {
        "task": task_key,
        "model": model_name,
        "tool_id": tool,
        "node_id": node,
        "annotation_set_id": ann_set,
        "requested_engine": requested_engine,
        "resolved_engine": resolved_engine,
        "auto_prefix": f"auto:{tool}:{node}",
    }


def run_inference_sample(
    db: Session,
    project: ProjectModel,
    sample: SampleModel,
    *,
    tool_id: str = "model_infer",
    node_id: str = "",
    task: str = "detect",
    model: str = "",
    conf: float = 0.45,
    iou: float = 0.5,
    annotation_set_id: str = "default",
    image_source: str = "original",
    engine: str = "mock",
    delete_existing: bool = True,
    commit: bool = False,
    strict: bool = False,
    info: Optional[Dict[str, Any]] = None,
) -> List[DetectionResult]:
    """对单个样本执行推理（真实引擎优先或 Mock）并写入标注集级 auto 标注。

    engine=mock 强制 Mock；engine=auto 真实引擎不可用时回退 Mock 并在 info/标注 meta
    记录 fallback_reason；显式 yolo/paddleocr 不可用时抛出 EngineUnavailable。
    strict=False 保持同步接口旧行为（缺图/引擎不可用跳过）；strict=True 供后台任务统计失败。
    """
    meta = normalize_request(
        task=task, model=model, tool_id=tool_id, node_id=node_id,
        annotation_set_id=annotation_set_id, engine=engine,
    )
    task_key = meta["task"]
    model_name = meta["model"]
    auto_prefix = meta["auto_prefix"]
    ann_set = meta["annotation_set_id"]
    requested_engine = meta["requested_engine"]
    target_engine = meta["resolved_engine"]

    if (sample.width <= 0 or sample.height <= 0) and sample.path:
        try:
            from PIL import Image
            if not os.path.isfile(sample.path):
                raise FileNotFoundError(sample.path)
            with Image.open(sample.path) as im:
                sample.width, sample.height = im.size
        except Exception as exc:  # noqa: BLE001
            if strict:
                raise ValueError(f"无法读取图片：{sample.path}") from exc
            return []
    if sample.width <= 0 or sample.height <= 0:
        if strict:
            raise ValueError(f"样本缺少图片尺寸：{sample.path or sample.sample_id}")
        return []

    orig_w, orig_h = int(sample.width), int(sample.height)
    gen_w, gen_h = orig_w, orig_h
    inv = None
    processed_img = None
    if str(image_source or "original") == "preprocessed" and project is not None:
        pipeline = {}
        if getattr(project, "pipeline_json", ""):
            try:
                pipeline = json.loads(project.pipeline_json) or {}
            except (ValueError, TypeError):
                pipeline = {}
        ops = upstream_preprocess_ops(pipeline, meta["node_id"])
        if ops:
            try:
                derived = ensure_derived(
                    project, sample, ops, use_cache=True, save_file=True
                )
                gen_w, gen_h = int(derived["width"]), int(derived["height"])
                inv = invert_affine(derived["affine"])
                processed_img = derived["image"]
            except Exception as exc:  # noqa: BLE001
                if strict:
                    raise ValueError(f"预处理失败：{exc}") from exc
                gen_w, gen_h, inv = orig_w, orig_h, None
                processed_img = None

    actual_engine = target_engine
    fallback_reason = ""
    dets: List[DetectionResult] = []
    try:
        engine_obj = get_engine(target_engine)
        if target_engine == MOCK_ENGINE:
            dets = engine_obj.predict(
                None,
                task=task_key,
                model=model_name,
                conf=float(conf),
                iou=float(iou),
                sample_path=sample.path,
                width=gen_w,
                height=gen_h,
            )
        else:
            image = processed_img
            if image is None:
                try:
                    from PIL import Image
                    if not sample.path or not os.path.isfile(sample.path):
                        raise FileNotFoundError(sample.path)
                    with Image.open(sample.path) as im:
                        image = im.convert("RGB")
                except Exception as exc:  # noqa: BLE001
                    if strict:
                        raise ValueError(f"无法读取图片：{sample.path}") from exc
                    return []
            dets = engine_obj.predict(
                image,
                task=task_key,
                model=model_name,
                conf=float(conf),
                iou=float(iou),
                sample_path=sample.path,
                width=gen_w,
                height=gen_h,
            )
    except EngineUnavailable as exc:
        if requested_engine != "auto":
            raise
        actual_engine = MOCK_ENGINE
        fallback_reason = str(exc)
        dets = get_engine(MOCK_ENGINE).predict(
            None,
            task=task_key,
            model=model_name,
            conf=float(conf),
            iou=float(iou),
            sample_path=sample.path,
            width=gen_w,
            height=gen_h,
        )

    if info is not None:
        info.update({
            "engine": actual_engine,
            "requested_engine": requested_engine,
            "fallback_reason": fallback_reason,
            "model": model_name,
            "task": task_key,
        })

    dets = [
        _map_result_to_original(d, inv, orig_w, orig_h) if inv is not None else d
        for d in dets
    ]

    if delete_existing:
        db.query(AnnotationModel).filter(
            AnnotationModel.sample_id == sample.id,
            AnnotationModel.annotation_set_id == ann_set,
            AnnotationModel.producer.startswith(f"{auto_prefix}:"),
        ).delete(synchronize_session=False)

    producer = f"{auto_prefix}:{task_key}:{actual_engine}"
    for d in dets:
        coords = d.coords if d.coords is not None else d.bbox
        ann_meta: Dict[str, Any] = dict(d.meta or {})
        ann_meta.update({
            "image_source": image_source,
            "engine": actual_engine,
        })
        if fallback_reason:
            ann_meta["engine_fallback_reason"] = fallback_reason
        label = "text" if d.ann_type == "ocr_quad" else d.label
        ann = AnnotationModel(
            ann_id=new_ann_id(),
            type=d.ann_type,
            label=label,
            coords_json=json.dumps(coords, ensure_ascii=False),
            text=d.text or "",
            producer=producer,
            confidence=d.confidence,
            locked=True,
            meta_json=json.dumps(ann_meta, ensure_ascii=False),
            annotation_set_id=ann_set,
            source_node_id=meta["node_id"],
            sample_id=sample.id,
        )
        db.add(ann)

    if commit:
        db.commit()
    else:
        db.flush()
    return dets
