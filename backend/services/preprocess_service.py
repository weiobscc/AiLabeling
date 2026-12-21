"""传统预处理服务 —— 生成派生图并记录变换参数。"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from PIL import Image, ImageEnhance, ImageFilter
from sqlalchemy.orm import Session

from backend.models import ProjectModel, SampleModel
from backend.services.project_service import resolve_project_root
from backend.tools_registry import TOOL_REGISTRY

PREPROCESS_TOOLS = {
    "preprocess_resize",
    "preprocess_rotate",
    "preprocess_gray",
    "preprocess_denoise",
    "preprocess_brightness",
}


def _apply(img: Image.Image, tool_id: str, params: Dict[str, Any]) -> tuple:
    iw, ih = img.size
    if tool_id == "preprocess_resize":
        tw = max(1, int(params.get("width", 640) or 640))
        th = max(1, int(params.get("height", 640) or 640))
        if bool(params.get("keep_ratio", True)):
            scale = min(tw / max(1, iw), th / max(1, ih))
            nw = max(1, int(round(iw * scale)))
            nh = max(1, int(round(ih * scale)))
        else:
            nw, nh = tw, th
        out = img.resize((nw, nh), Image.Resampling.LANCZOS)
        transform = {
            "op": "resize",
            "src_size": [iw, ih],
            "dst_size": [nw, nh],
            "scale": [nw / max(1, iw), nh / max(1, ih)],
        }
        return out, transform

    if tool_id == "preprocess_rotate":
        angle = float(params.get("angle", 0.0) or 0.0)
        expand = bool(params.get("expand", True))
        out = img.rotate(angle, expand=expand)
        transform = {
            "op": "rotate",
            "angle": angle,
            "expand": expand,
            "src_size": [iw, ih],
            "dst_size": list(out.size),
        }
        return out, transform

    if tool_id == "preprocess_gray":
        out = img.convert("L")
        return out, {"op": "gray", "src_size": [iw, ih], "dst_size": list(out.size)}

    if tool_id == "preprocess_denoise":
        size = int(params.get("size", 3) or 3)
        if size < 3:
            size = 3
        if size % 2 == 0:
            size += 1
        out = img.filter(ImageFilter.MedianFilter(size=size))
        return out, {"op": "denoise", "size": size, "src_size": [iw, ih], "dst_size": list(out.size)}

    if tool_id == "preprocess_brightness":
        factor = float(params.get("factor", 1.2) or 1.2)
        out = ImageEnhance.Brightness(img).enhance(factor)
        return out, {"op": "brightness", "factor": factor, "src_size": [iw, ih], "dst_size": list(out.size)}

    raise ValueError(f"不支持的预处理工具: {tool_id}")


def _params_hash(tool_id: str, params: Dict[str, Any]) -> str:
    raw = json.dumps({"tool": tool_id, "params": params}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def run_preprocess(
    db: Session,
    project_id: int,
    tool_id: str,
    params: Dict[str, Any],
    sample_ids: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise ValueError("项目不存在")
    meta = TOOL_REGISTRY.get(tool_id)
    if not meta or meta.get("kind") != "preprocess" or tool_id not in PREPROCESS_TOOLS:
        raise ValueError(f"不是有效的预处理节点: {tool_id}")

    root = resolve_project_root(project)
    out_dir = os.path.join(root, "derived", tool_id)
    os.makedirs(out_dir, exist_ok=True)

    q = db.query(SampleModel).filter(SampleModel.project_id == project_id)
    if sample_ids:
        q = q.filter(SampleModel.id.in_(sample_ids))
    samples = q.order_by(SampleModel.path).all()

    digest = _params_hash(tool_id, params)
    results: List[Dict[str, Any]] = []
    for sample in samples:
        if not sample.path or not os.path.isfile(sample.path):
            continue
        try:
            with Image.open(sample.path) as img:
                out_img, transform = _apply(img.convert("RGB"), tool_id, params)
        except Exception:  # noqa: BLE001 - 单张损坏不影响批处理
            continue
        stem = os.path.splitext(os.path.basename(sample.path))[0]
        filename = f"{stem}_{digest}.png"
        derived_path = os.path.join(out_dir, filename)
        out_img.save(derived_path, format="PNG")
        sample.meta_json = json.dumps(
            {**(json.loads(sample.meta_json) if sample.meta_json else {}),
             "derived": {tool_id: derived_path}},
            ensure_ascii=False,
        )
        results.append({
            "sample_id": sample.id,
            "source_path": sample.path,
            "derived_path": derived_path,
            "width": out_img.width,
            "height": out_img.height,
            "transform": transform,
        })

    db.commit()
    return results
