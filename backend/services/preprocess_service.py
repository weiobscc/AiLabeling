"""传统预处理服务 —— 生成派生图并记录变换参数。"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from PIL import Image, ImageEnhance, ImageFilter
from sqlalchemy.orm import Session

from backend.models import ProjectModel, SampleModel
from backend.services.project_service import resolve_project_root
from backend.tools_registry import TOOL_REGISTRY, default_params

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


# ---------------------------------------------------------------------- #
# 预处理链与坐标映射（仿射变换：x' = a*x + b*y + c; y' = d*x + e*y + f）
# ---------------------------------------------------------------------- #
Affine = Tuple[float, float, float, float, float, float]
_IDENTITY: Affine = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def compose_affine(outer: Affine, inner: Affine) -> Affine:
    """先 inner 后 outer 的复合仿射。"""
    a1, b1, c1, d1, e1, f1 = outer
    a2, b2, c2, d2, e2, f2 = inner
    return (
        a1 * a2 + b1 * d2,
        a1 * b2 + b1 * e2,
        a1 * c2 + b1 * f2 + c1,
        d1 * a2 + e1 * d2,
        d1 * b2 + e1 * e2,
        d1 * c2 + e1 * f2 + f1,
    )


def invert_affine(affine: Affine) -> Affine:
    """求仿射逆变换（用于把预处理图坐标映射回原图坐标）。"""
    a, b, c, d, e, f = affine
    det = a * e - b * d
    if abs(det) < 1e-12:
        return _IDENTITY
    ia = e / det
    ib = -b / det
    id_ = -d / det
    ie = a / det
    ic = -(ia * c + ib * f)
    if_ = -(id_ * c + ie * f)
    return (ia, ib, ic, id_, ie, if_)


def apply_affine_point(affine: Affine, pt: Iterable[float]) -> Tuple[float, float]:
    a, b, c, d, e, f = affine
    x, y = float(pt[0]), float(pt[1])
    return a * x + b * y + c, d * x + e * y + f


def _step_affine(transform: Dict[str, Any], src_w: int, src_h: int,
                 dst_w: int, dst_h: int) -> Affine:
    op = transform.get("op")
    if op == "resize":
        sx = dst_w / max(1, src_w)
        sy = dst_h / max(1, src_h)
        return (sx, 0.0, 0.0, 0.0, sy, 0.0)
    if op == "rotate":
        angle = math.radians(float(transform.get("angle", 0.0) or 0.0))
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        cx, cy = src_w / 2.0, src_h / 2.0
        nx, ny = dst_w / 2.0, dst_h / 2.0
        return (
            cos_a, sin_a, nx - cx * cos_a - cy * sin_a,
            -sin_a, cos_a, ny + cx * sin_a - cy * cos_a,
        )
    return _IDENTITY


def apply_preprocess_chain(
    img: Image.Image,
    ops: List[Tuple[str, Dict[str, Any]]],
) -> Tuple[Image.Image, Affine, List[Dict[str, Any]]]:
    """按顺序应用预处理链，返回最终图像、原图→结果图仿射与每步信息。"""
    current = img
    affine: Affine = _IDENTITY
    steps: List[Dict[str, Any]] = []
    for tool_id, params in ops:
        sw, sh = current.size
        next_img, transform = _apply(current, tool_id, params or {})
        dw, dh = next_img.size
        affine = compose_affine(_step_affine(transform, sw, sh, dw, dh), affine)
        steps.append({
            "tool_id": tool_id,
            "params": dict(params or {}),
            "transform": transform,
        })
        current = next_img
    return current, affine, steps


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

    q = db.query(SampleModel).filter(SampleModel.project_id == project_id)
    if sample_ids:
        q = q.filter(SampleModel.id.in_(sample_ids))
    samples = q.order_by(SampleModel.path).all()

    ops = [(tool_id, dict(params or {}))]
    results: List[Dict[str, Any]] = []
    for sample in samples:
        if not sample.path or not os.path.isfile(sample.path):
            continue
        try:
            info = ensure_derived(
                project, sample, ops, use_cache=False, save_file=True
            )
        except Exception:  # noqa: BLE001 - 单张损坏不影响批处理
            continue
        steps = info.get("steps") or []
        transform = steps[0].get("transform", {}) if steps else {}
        results.append({
            "sample_id": sample.id,
            "source_path": sample.path,
            "derived_path": info["path"],
            "width": info["width"],
            "height": info["height"],
            "transform": transform,
        })

    db.commit()
    return results


# ---------------------------------------------------------------------- #
# 预处理链与稳定缓存（按 chain_hash + sample 缓存）
# ---------------------------------------------------------------------- #
def _load_json(text: str, default):
    if not text:
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default


def chain_hash(ops: List[Tuple[str, Dict[str, Any]]]) -> str:
    """由预处理节点序列与参数生成稳定链身份。"""
    raw = json.dumps(
        [{"tool": tool_id, "params": params} for tool_id, params in (ops or [])],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _ensure_derived_meta(sample: SampleModel, chain: str, info: Dict[str, Any]) -> None:
    meta = _load_json(sample.meta_json, {}) if sample.meta_json else {}
    if not isinstance(meta, dict):
        meta = {}
    derived = meta.get("derived")
    if not isinstance(derived, dict):
        derived = {}
    derived[str(chain)] = info
    meta["derived"] = derived
    sample.meta_json = json.dumps(meta, ensure_ascii=False)


def derived_meta(sample: SampleModel, chain: str) -> Dict[str, Any]:
    meta = _load_json(sample.meta_json, {}) if sample.meta_json else {}
    if not isinstance(meta, dict):
        return {}
    derived = meta.get("derived")
    if not isinstance(derived, dict):
        return {}
    info = derived.get(str(chain))
    return info if isinstance(info, dict) else {}


def ensure_derived(
    project: ProjectModel,
    sample: SampleModel,
    ops: List[Tuple[str, Dict[str, Any]]],
    *,
    use_cache: bool = True,
    save_file: bool = True,
) -> Dict[str, Any]:
    """按预处理链生成/复用派生图。

    返回 {image, affine, steps, path, width, height, chain_hash, cached}；
    缓存键为 (sample_id, chain_hash)，元数据写入 sample.meta_json.derived[chain_hash]。
    """
    ops = list(ops or [])
    chain = chain_hash(ops)
    cached_info = derived_meta(sample, chain) if use_cache else {}
    if (
        use_cache
        and cached_info.get("chain_hash") == chain
        and cached_info.get("path")
        and os.path.isfile(str(cached_info["path"]))
    ):
        try:
            with Image.open(cached_info["path"]) as im:
                img = im.convert("RGB").copy()
            affine_raw = cached_info.get("affine") or list(_IDENTITY)
            affine = (
                tuple(float(v) for v in affine_raw)
                if len(affine_raw) == 6 else _IDENTITY
            )
            return {
                "image": img,
                "affine": affine,
                "steps": list(cached_info.get("steps") or []),
                "path": str(cached_info["path"]),
                "width": img.width,
                "height": img.height,
                "chain_hash": chain,
                "cached": True,
            }
        except Exception:  # noqa: BLE001
            cached_info = {}

    if not sample.path or not os.path.isfile(sample.path):
        raise ValueError(f"样本原图不存在：{sample.path}")
    with Image.open(sample.path) as im:
        src = im.convert("RGB")
    if not ops:
        info = {
            "chain_hash": chain,
            "path": sample.path,
            "width": int(src.width),
            "height": int(src.height),
            "affine": list(_IDENTITY),
            "steps": [],
            "ops": [],
        }
        if use_cache:
            _ensure_derived_meta(sample, chain, info)
        return {
            "image": src.copy(),
            "affine": _IDENTITY,
            "steps": [],
            "path": sample.path,
            "width": int(src.width),
            "height": int(src.height),
            "chain_hash": chain,
            "cached": False,
        }

    out_img, affine, steps = apply_preprocess_chain(src, ops)
    derived_path = ""
    if save_file:
        root = resolve_project_root(project)
        out_dir = os.path.join(root, "derived", "chains", chain)
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(sample.path))[0]
        safe_stem = "".join(
            ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in stem
        ) or "image"
        derived_path = os.path.join(
            out_dir, f"{int(getattr(sample, 'id', 0) or 0)}_{safe_stem}.png"
        )
        out_img.save(derived_path, format="PNG")
    if use_cache and derived_path:
        _ensure_derived_meta(sample, chain, {
            "chain_hash": chain,
            "path": derived_path,
            "width": int(out_img.width),
            "height": int(out_img.height),
            "affine": list(affine),
            "steps": steps,
            "ops": [tool_id for tool_id, _ in ops],
        })
    return {
        "image": out_img,
        "affine": affine,
        "steps": steps,
        "path": derived_path or sample.path,
        "width": int(out_img.width),
        "height": int(out_img.height),
        "chain_hash": chain,
        "cached": False,
    }


def run_chain_preprocess(
    db: Session,
    project_id: int,
    ops: List[Tuple[str, Dict[str, Any]]],
    sample_ids: Optional[List[int]] = None,
    *,
    use_cache: bool = True,
    on_progress: Optional[Callable[..., None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """批量生成/复用指定预处理链的派生图（支持进度回调与取消检查）。"""
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise ValueError("项目不存在")
    ops = list(ops or [])
    chain = chain_hash(ops)
    q = db.query(SampleModel).filter(SampleModel.project_id == project_id)
    if sample_ids:
        q = q.filter(SampleModel.id.in_(sample_ids))
    samples = q.order_by(SampleModel.path).all()
    total = len(samples)
    results: List[Dict[str, Any]] = []
    for idx, sample in enumerate(samples):
        if cancel_check is not None:
            cancel_check()
        if not sample.path or not os.path.isfile(sample.path):
            if on_progress is not None:
                on_progress(idx + 1, total, sample, None, "原图不存在")
            continue
        try:
            info = ensure_derived(
                project, sample, ops, use_cache=use_cache, save_file=True
            )
        except Exception as exc:  # noqa: BLE001
            if on_progress is not None:
                on_progress(idx + 1, total, sample, None, str(exc))
            continue
        item = {
            "sample_id": sample.id,
            "source_path": sample.path,
            "derived_path": info["path"],
            "width": info["width"],
            "height": info["height"],
            "chain_hash": info["chain_hash"],
            "cached": info["cached"],
            "affine": [float(v) for v in info["affine"]],
            "steps": info["steps"],
            "ops": [tool_id for tool_id, _ in ops],
        }
        results.append(item)
        if on_progress is not None:
            on_progress(idx + 1, total, sample, info, "")
    db.commit()
    return {
        "chain_hash": chain,
        "ops": [tool_id for tool_id, _ in ops],
        "results": results,
    }


def run_node_preprocess(
    db: Session,
    project_id: int,
    node_id: str,
    sample_ids: Optional[List[int]] = None,
    *,
    include_self: bool = True,
    use_cache: bool = True,
    on_progress: Optional[Callable[..., None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """按流程节点上游预处理链生成派生图。"""
    from backend.services.pipeline_service import upstream_preprocess_ops

    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise ValueError("项目不存在")
    pipeline = _load_json(project.pipeline_json, {}) or {}
    ops = upstream_preprocess_ops(
        pipeline, str(node_id or ""), include_self=include_self
    )
    report = run_chain_preprocess(
        db, project_id, ops, sample_ids,
        use_cache=use_cache, on_progress=on_progress, cancel_check=cancel_check,
    )
    return {"node_id": str(node_id or ""), **report}


def preview_node_preprocess(
    db: Session,
    project_id: int,
    node_id: str,
    sample_id: int,
    *,
    include_self: bool = True,
    max_size: int = 1600,
) -> Dict[str, Any]:
    """内存中生成单张预处理预览（不落盘、不写样本元数据；按 max_size 降采样后以 JPEG 返回）。"""
    from backend.services.pipeline_service import upstream_preprocess_ops

    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise ValueError("项目不存在")
    sample = (
        db.query(SampleModel)
        .filter(SampleModel.id == int(sample_id), SampleModel.project_id == project_id)
        .first()
    )
    if not sample:
        raise ValueError("样本不存在")
    if not sample.path or not os.path.isfile(sample.path):
        raise ValueError(f"样本原图不存在：{sample.path}")
    pipeline = _load_json(project.pipeline_json, {}) or {}
    ops = upstream_preprocess_ops(
        pipeline, str(node_id or ""), include_self=include_self
    )
    with Image.open(sample.path) as im:
        src = im.convert("RGB")
    out_img, affine, steps = apply_preprocess_chain(src, ops)
    full_w, full_h = out_img.size
    limit = max(0, int(max_size or 0))
    if limit and max(full_w, full_h) > limit:
        scale = limit / float(max(full_w, full_h))
        pw = max(1, int(round(full_w * scale)))
        ph = max(1, int(round(full_h * scale)))
        out_img = out_img.resize((pw, ph), Image.Resampling.BILINEAR)
        scale_affine: Affine = (
            pw / max(1, full_w), 0.0, 0.0,
            0.0, ph / max(1, full_h), 0.0,
        )
        affine = compose_affine(scale_affine, affine)
    buf = io.BytesIO()
    out_img.save(buf, format="JPEG", quality=85)
    return {
        "node_id": str(node_id or ""),
        "sample_id": int(sample.id),
        "source_path": sample.path,
        "chain_hash": chain_hash(ops),
        "ops": [tool_id for tool_id, _ in ops],
        "width": int(out_img.width),
        "height": int(out_img.height),
        "affine": [float(v) for v in affine],
        "steps": steps,
        "image_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
    }
