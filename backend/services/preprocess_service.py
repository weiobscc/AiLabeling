"""传统预处理服务 —— 生成派生图并记录变换参数。"""
from __future__ import annotations

import hashlib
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


# ---------------------------------------------------------------------- #
# 分支级预处理链与派生图缓存
# ---------------------------------------------------------------------- #
def _load_json(text: str, default):
    if not text:
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default


def branch_preprocess_ops(
    project: ProjectModel, branch_id: str = "default"
) -> List[Tuple[str, Dict[str, Any]]]:
    """按流程顺序提取指定分支的预处理节点链。"""
    from backend.services.pipeline_service import DEFAULT_BRANCH_ID

    target = str(branch_id or DEFAULT_BRANCH_ID)
    pipeline = _load_json(project.pipeline_json, {}) or {}
    nodes = pipeline.get("nodes", []) if isinstance(pipeline, dict) else []
    ordered = sorted(
        [n for n in nodes if isinstance(n, dict)],
        key=lambda n: (int(n.get("level", 0) or 0), int(n.get("order", 0) or 0)),
    )
    ops: List[Tuple[str, Dict[str, Any]]] = []
    for node in ordered:
        node_branch = str(node.get("branch_id") or DEFAULT_BRANCH_ID)
        if node_branch != target:
            continue
        tool_id = str(node.get("tool_id") or "")
        if tool_id not in PREPROCESS_TOOLS or tool_id not in TOOL_REGISTRY:
            continue
        params = default_params(tool_id)
        if isinstance(node.get("params"), dict):
            params.update(node["params"])
        ops.append((tool_id, params))
    return ops


def branch_chain_hash(ops: List[Tuple[str, Dict[str, Any]]]) -> str:
    raw = json.dumps(
        [{"tool": tool_id, "params": params} for tool_id, params in ops],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _safe_branch_dir(branch_id: str) -> str:
    safe = "".join(
        ch if ch.isalnum() or ch in ("-", "_", ".") else "_"
        for ch in str(branch_id or "default")
    )
    return safe or "default"


def _ensure_branch_meta(sample: SampleModel, branch_id: str, info: Dict[str, Any]) -> None:
    meta = _load_json(sample.meta_json, {}) if sample.meta_json else {}
    if not isinstance(meta, dict):
        meta = {}
    branch_derived = meta.get("branch_derived")
    if not isinstance(branch_derived, dict):
        branch_derived = {}
    branch_derived[branch_id] = info
    meta["branch_derived"] = branch_derived
    sample.meta_json = json.dumps(meta, ensure_ascii=False)


def branch_derived_meta(sample: SampleModel, branch_id: str) -> Dict[str, Any]:
    meta = _load_json(sample.meta_json, {}) if sample.meta_json else {}
    if not isinstance(meta, dict):
        return {}
    branch_derived = meta.get("branch_derived")
    if not isinstance(branch_derived, dict):
        return {}
    info = branch_derived.get(str(branch_id or "default"))
    return info if isinstance(info, dict) else {}


def ensure_branch_derived(
    project: ProjectModel,
    sample: SampleModel,
    branch_id: str = "default",
    ops: Optional[List[Tuple[str, Dict[str, Any]]]] = None,
    *,
    use_cache: bool = True,
    save_file: bool = True,
) -> Dict[str, Any]:
    """生成/复用分支预处理派生图。

    返回 {image, affine, steps, path, width, height, chain_hash, cached}；
    缓存在 sample.meta_json.branch_derived[branch_id]，按 (sample, chain_hash) 复用。
    """
    if ops is None:
        ops = branch_preprocess_ops(project, branch_id)
    chain_hash = branch_chain_hash(ops)
    branch_key = str(branch_id or "default")
    cached_info = branch_derived_meta(sample, branch_key) if use_cache else {}
    if (
        use_cache
        and cached_info.get("chain_hash") == chain_hash
        and cached_info.get("path")
        and os.path.isfile(str(cached_info["path"]))
    ):
        try:
            with Image.open(cached_info["path"]) as im:
                img = im.convert("RGB").copy()
            affine_raw = cached_info.get("affine") or list(_IDENTITY)
            affine = tuple(float(v) for v in affine_raw) if len(affine_raw) == 6 else _IDENTITY
            return {
                "image": img,
                "affine": affine,
                "steps": list(cached_info.get("steps") or []),
                "path": str(cached_info["path"]),
                "width": img.width,
                "height": img.height,
                "chain_hash": chain_hash,
                "cached": True,
            }
        except Exception:  # noqa: BLE001 - 缓存文件损坏时重新生成
            cached_info = {}

    if not sample.path or not os.path.isfile(sample.path):
        raise ValueError(f"样本原图不存在：{sample.path}")
    with Image.open(sample.path) as im:
        src = im.convert("RGB")
    if not ops:
        info = {
            "chain_hash": chain_hash,
            "path": sample.path,
            "width": int(src.width),
            "height": int(src.height),
            "affine": list(_IDENTITY),
            "steps": [],
            "ops": [],
        }
        if use_cache:
            _ensure_branch_meta(sample, branch_key, info)
        return {
            "image": src.copy(),
            "affine": _IDENTITY,
            "steps": [],
            "path": sample.path,
            "width": int(src.width),
            "height": int(src.height),
            "chain_hash": chain_hash,
            "cached": False,
        }

    out_img, affine, steps = apply_preprocess_chain(src, ops)
    derived_path = ""
    if save_file:
        root = resolve_project_root(project)
        out_dir = os.path.join(
            root, "derived", "branches", _safe_branch_dir(branch_key)
        )
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(sample.path))[0]
        derived_path = os.path.join(out_dir, f"{stem}_{chain_hash}.png")
        out_img.save(derived_path, format="PNG")
    if use_cache and derived_path:
        _ensure_branch_meta(sample, branch_key, {
            "chain_hash": chain_hash,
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
        "chain_hash": chain_hash,
        "cached": False,
    }


def run_branch_preprocess(
    db: Session,
    project_id: int,
    branch_id: str = "default",
    sample_ids: Optional[List[int]] = None,
    *,
    use_cache: bool = True,
    on_progress: Optional[Callable[..., None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """批量生成/复用指定分支的预处理链派生图（支持进度回调与取消检查）。"""
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise ValueError("项目不存在")
    target = str(branch_id or "default")
    ops = branch_preprocess_ops(project, target)
    chain_hash = branch_chain_hash(ops)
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
            info = ensure_branch_derived(
                project, sample, target, ops, use_cache=use_cache, save_file=True
            )
        except Exception as exc:  # noqa: BLE001 - 单张失败不影响批处理
            if on_progress is not None:
                on_progress(idx + 1, total, sample, None, str(exc))
            continue
        item = {
            "sample_id": sample.id,
            "source_path": sample.path,
            "derived_path": info["path"],
            "width": info["width"],
            "height": info["height"],
            "branch_id": target,
            "chain_hash": info["chain_hash"],
            "cached": info["cached"],
            "affine": [float(v) for v in info["affine"]],
            "steps": info["steps"],
        }
        results.append(item)
        if on_progress is not None:
            on_progress(idx + 1, total, sample, info, "")
    db.commit()
    return {
        "branch_id": target,
        "chain_hash": chain_hash,
        "ops": [tool_id for tool_id, _ in ops],
        "results": results,
    }
