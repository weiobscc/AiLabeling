"""模型推理 API 路由（统一推理节点 model_infer）。

按 `task` 分派 Mock 结果类型（真实引擎接入后由对应模型输出决定）：
    detect → rect；segment → poly；obb → obb；pose → keypoint；
    classify → cls；ocr → ocr_quad。
每个节点实例的结果按 `auto:<tool_id>:<node_id>` 前缀归属，重跑仅覆盖本节点结果。
"""
from __future__ import annotations

import json
import math
import random
from typing import Callable, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import AnnotationModel, ProjectModel, SampleModel, new_ann_id
from backend.schemas import DetectionRequest, DetectionResponse, DetectionResult
from backend.services.preprocess_service import (
    apply_affine_point,
    branch_preprocess_ops,
    ensure_branch_derived,
    invert_affine,
)
from backend.tools_registry import INFERENCE_TASKS, inference_default_model

router = APIRouter(prefix="/api/detection", tags=["detection"])

_MOCK_LABELS = ["person", "dog", "cat", "car", "truck", "bicycle", "bird", "chair"]
_MOCK_TEXTS = ["hello", "PLC-01", "2026-12", "SAMPLE", "检测文本"]


def _random_boxes(
    width: int, height: int, rnd: random.Random, conf_threshold: float
) -> List[tuple]:
    count = rnd.randint(2, 4)
    items = []
    for _ in range(count):
        conf = rnd.uniform(0.42, 0.96)
        if conf < conf_threshold:
            continue
        label = rnd.choice(_MOCK_LABELS)
        box_w = min(float(width) * 0.9, max(24.0, width * rnd.uniform(0.06, 0.38)))
        box_h = min(float(height) * 0.9, max(24.0, height * rnd.uniform(0.06, 0.38)))
        x1 = rnd.uniform(0.0, max(0.0, width - box_w))
        y1 = rnd.uniform(0.0, max(0.0, height - box_h))
        items.append((label, [x1, y1, x1 + box_w, y1 + box_h], conf))
    return items


def _bbox_of(points: List[List[float]]) -> List[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _mock_detect(
    width: int, height: int, seed_text: str, conf_threshold: float
) -> List[DetectionResult]:
    if width <= 0 or height <= 0:
        return []
    rnd = random.Random(seed_text or "mock")
    return [
        DetectionResult(
            label=label,
            bbox=box,
            confidence=round(conf, 4),
            ann_type="rect",
        )
        for label, box, conf in _random_boxes(width, height, rnd, conf_threshold)
    ]


def _mock_segment(
    width: int, height: int, seed_text: str, conf_threshold: float
) -> List[DetectionResult]:
    if width <= 0 or height <= 0:
        return []
    rnd = random.Random(seed_text or "seg-mock")
    results = []
    for label, (x1, y1, x2, y2), conf in _random_boxes(
        width, height, rnd, conf_threshold
    ):
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        poly = [[cx, y1], [x2, cy], [cx, y2], [x1, cy]]
        results.append(DetectionResult(
            label=label,
            bbox=[x1, y1, x2, y2],
            confidence=round(conf, 4),
            coords=poly,
            ann_type="poly",
        ))
    return results


def _mock_obb(
    width: int, height: int, seed_text: str, conf_threshold: float
) -> List[DetectionResult]:
    if width <= 0 or height <= 0:
        return []
    rnd = random.Random(seed_text or "obb-mock")
    results = []
    for _ in range(rnd.randint(1, 3)):
        conf = rnd.uniform(0.42, 0.96)
        if conf < conf_threshold:
            continue
        label = rnd.choice(_MOCK_LABELS)
        bw = max(24.0, width * rnd.uniform(0.1, 0.3))
        bh = max(24.0, height * rnd.uniform(0.1, 0.3))
        angle = math.radians(rnd.uniform(-25.0, 25.0))
        ca, sa = math.cos(angle), math.sin(angle)
        corners = [(-bw / 2, -bh / 2), (bw / 2, -bh / 2), (bw / 2, bh / 2), (-bw / 2, bh / 2)]
        rot = [(px * ca - py * sa, px * sa + py * ca) for px, py in corners]
        hx = max(abs(px) for px, _ in rot) or 1.0
        hy = max(abs(py) for _, py in rot) or 1.0
        scale = 1.0
        if 2 * hx > width:
            scale = min(scale, width / (2 * hx) * 0.96)
        if 2 * hy > height:
            scale = min(scale, height / (2 * hy) * 0.96)
        rot = [(px * scale, py * scale) for px, py in rot]
        hx *= scale
        hy *= scale
        cx = rnd.uniform(hx, max(hx, width - hx)) if width > 2 * hx else width / 2.0
        cy = rnd.uniform(hy, max(hy, height - hy)) if height > 2 * hy else height / 2.0
        pts = [
            [max(0.0, min(float(width), cx + px)), max(0.0, min(float(height), cy + py))]
            for px, py in rot
        ]
        results.append(DetectionResult(
            label=label,
            bbox=_bbox_of(pts),
            confidence=round(conf, 4),
            coords=pts,
            ann_type="obb",
        ))
    return results


def _mock_pose(
    width: int, height: int, seed_text: str, conf_threshold: float
) -> List[DetectionResult]:
    if width <= 0 or height <= 0:
        return []
    rnd = random.Random(seed_text or "pose-mock")
    offsets = [(0.0, -1.0), (-0.7, -0.35), (0.7, -0.35), (-0.45, 0.75), (0.45, 0.75)]
    results = []
    for _ in range(rnd.randint(1, 3)):
        conf = rnd.uniform(0.42, 0.96)
        if conf < conf_threshold:
            continue
        label = rnd.choice(_MOCK_LABELS)
        spread = max(24.0, min(width, height) * rnd.uniform(0.06, 0.16))
        cx = rnd.uniform(0.2 * width, max(0.2 * width, 0.8 * width))
        cy = rnd.uniform(0.25 * height, max(0.25 * height, 0.75 * height))
        pts = [
            [
                max(0.0, min(float(width), cx + ox * spread)),
                max(0.0, min(float(height), cy + oy * spread)),
            ]
            for ox, oy in offsets
        ]
        results.append(DetectionResult(
            label=label,
            bbox=_bbox_of(pts),
            confidence=round(conf, 4),
            coords=pts,
            ann_type="keypoint",
        ))
    return results


def _mock_classify(
    width: int, height: int, seed_text: str, conf_threshold: float
) -> List[DetectionResult]:
    if width <= 0 or height <= 0:
        return []
    rnd = random.Random(seed_text or "cls-mock")
    conf = rnd.uniform(0.42, 0.96)
    if conf < conf_threshold:
        return []
    return [DetectionResult(
        label=rnd.choice(_MOCK_LABELS),
        bbox=[],
        confidence=round(conf, 4),
        coords=[],
        ann_type="cls",
    )]


def _mock_ocr(
    width: int, height: int, seed_text: str, conf_threshold: float
) -> List[DetectionResult]:
    if width <= 0 or height <= 0:
        return []
    rnd = random.Random(seed_text or "ocr-mock")
    count = rnd.randint(1, 3)
    results = []
    for _ in range(count):
        w = max(40.0, width * rnd.uniform(0.15, 0.5))
        h = max(20.0, height * rnd.uniform(0.05, 0.16))
        x = rnd.uniform(0, max(1.0, width - w))
        y = rnd.uniform(0, max(1.0, height - h))
        conf = rnd.uniform(0.55, 0.97)
        if conf < conf_threshold:
            continue
        quad = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        results.append(DetectionResult(
            label="text",
            bbox=[x, y, x + w, y + h],
            confidence=round(conf, 4),
            coords=quad,
            ann_type="ocr_quad",
            text=rnd.choice(_MOCK_TEXTS),
        ))
    return results


_MOCK_GENERATORS: Dict[str, Callable[[int, int, str, float], List[DetectionResult]]] = {
    "detect": _mock_detect,
    "segment": _mock_segment,
    "obb": _mock_obb,
    "pose": _mock_pose,
    "classify": _mock_classify,
    "ocr": _mock_ocr,
}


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
            coords=bbox, ann_type=d.ann_type, text=d.text,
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
        coords=mapped, ann_type=d.ann_type, text=d.text,
    )


@router.post("/run", response_model=List[DetectionResponse])
def run_detection(body: DetectionRequest, db: Session = Depends(get_db)):
    sample_ids = body.sample_ids
    if not sample_ids:
        raise HTTPException(status_code=400, detail="请指定需要推理的样本 ID")

    task = (body.task or "detect").strip() or "detect"
    if task not in INFERENCE_TASKS:
        raise HTTPException(status_code=400, detail=f"未知推理任务：{task}")
    try:
        default_model = inference_default_model(task)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    model = (body.model or "").strip() or default_model
    tool_id = (body.tool_id or "model_infer").strip() or "model_infer"
    node_key = (body.node_id or "").strip() or "default"
    auto_prefix = f"auto:{tool_id}:{node_key}"
    producer = f"{auto_prefix}:{task}:mock"
    generator = _MOCK_GENERATORS[task]
    branch_id = str(body.branch_id or "default").strip() or "default"
    use_preprocessed = str(body.image_source or "original") == "preprocessed"
    project_cache: Dict[int, ProjectModel] = {}

    results: List[DetectionResponse] = []
    for sid in sample_ids:
        s = db.query(SampleModel).filter(SampleModel.id == sid).first()
        if not s:
            continue
        if (s.width <= 0 or s.height <= 0) and s.path:
            try:
                from PIL import Image
                with Image.open(s.path) as im:
                    s.width, s.height = im.size
            except Exception:  # noqa: BLE001
                pass
        if s.width <= 0 or s.height <= 0:
            continue
        orig_w, orig_h = int(s.width), int(s.height)
        gen_w, gen_h = orig_w, orig_h
        inv = None
        if use_preprocessed:
            project = project_cache.get(s.project_id)
            if project is None:
                project = db.query(ProjectModel).filter(
                    ProjectModel.id == s.project_id
                ).first()
                project_cache[s.project_id] = project
            if project is not None:
                ops = branch_preprocess_ops(project, branch_id)
                if ops:
                    try:
                        derived = ensure_branch_derived(
                            project, s, branch_id, ops, use_cache=True, save_file=True
                        )
                        gen_w, gen_h = int(derived["width"]), int(derived["height"])
                        inv = invert_affine(derived["affine"])
                    except Exception:  # noqa: BLE001 - 预处理失败回退原图
                        gen_w, gen_h, inv = orig_w, orig_h, None

        db.query(AnnotationModel).filter(
            AnnotationModel.sample_id == s.id,
            AnnotationModel.branch_id == branch_id,
            AnnotationModel.producer.startswith(f"{auto_prefix}:"),
        ).delete(synchronize_session=False)

        raw_dets = generator(gen_w, gen_h, f"{s.path}:{model}:{task}", body.conf)
        dets = [
            _map_result_to_original(d, inv, orig_w, orig_h) if inv is not None else d
            for d in raw_dets
        ]

        for d in dets:
            coords = d.coords if d.coords is not None else d.bbox
            ann = AnnotationModel(
                ann_id=new_ann_id(),
                type=d.ann_type,
                label=d.label,
                coords_json=json.dumps(coords, ensure_ascii=False),
                text=d.text or "",
                producer=producer,
                confidence=d.confidence,
                locked=True,
                meta_json=json.dumps({"image_source": body.image_source}),
                branch_id=branch_id,
                annotation_set_id=branch_id,
                sample_id=s.id,
            )
            db.add(ann)

        results.append(DetectionResponse(
            sample_id=sid,
            results=dets,
            count=len(dets),
        ))

    db.commit()
    return results


@router.post("/clear")
def clear_detection(
    sample_id: int,
    producer: str = "auto:model_infer:default:",
    branch_id: str = "default",
    db: Session = Depends(get_db),
):
    s = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="样本不存在")
    branch = str(branch_id or "default").strip() or "default"
    q = db.query(AnnotationModel).filter(
        AnnotationModel.sample_id == s.id,
        AnnotationModel.branch_id == branch,
        (AnnotationModel.producer == producer)
        | AnnotationModel.producer.startswith(producer),
    )
    cleared = q.delete(synchronize_session=False)
    db.commit()
    return {"cleared": cleared}
