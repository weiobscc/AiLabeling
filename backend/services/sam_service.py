"""交互式辅助分割（SAM 2.1）服务。

当前为确定性 Mock：根据点/框提示在图像范围内生成贴合提示范围的多边形；
真实 SAM 2.1 引擎接入时，从 backend/model_zoo/sam/ 加载权重，
对外接口保持不变。
"""
from __future__ import annotations

import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

from backend.services.inference_engines import (
    EngineUnavailable,
    ensure_engine_environment,
)
from backend.services.model_store import model_info

SAM_MODELS: List[Dict[str, str]] = [
    {
        "id": "sam2_tiny",
        "label": "SAM 2.1 Tiny",
        "file": "sam2.1_hiera_tiny.pt",
        "description": "极速轻量权重，适合 CPU / 低显存交互分割",
    },
    {
        "id": "sam2_small",
        "label": "SAM 2.1 Small",
        "file": "sam2.1_hiera_small.pt",
        "description": "速度与精度均衡",
    },
    {
        "id": "sam2_base_plus",
        "label": "SAM 2.1 Base+",
        "file": "sam2.1_hiera_base_plus.pt",
        "description": "更高精度，适合复杂轮廓",
    },
    {
        "id": "sam2_large",
        "label": "SAM 2.1 Large",
        "file": "sam2.1_hiera_large.pt",
        "description": "最高精度，显存与磁盘占用较大",
    },
]

_DEFAULT_MODEL = SAM_MODELS[0]["id"]


def get_sam_model(model_id: str) -> Dict[str, str]:
    key = (model_id or _DEFAULT_MODEL).strip() or _DEFAULT_MODEL
    for spec in SAM_MODELS:
        if spec["id"] == key:
            return spec
    raise KeyError(f"未知 SAM 模型：{model_id}")


def list_sam_models() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for spec in SAM_MODELS:
        info = model_info("sam", spec["file"])
        out.append({
            **spec,
            "installed": bool(info["installed"]),
            "path": str(info["path"]),
        })
    return out


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _ellipse_polygon(
    x1: float, y1: float, x2: float, y2: float,
    width: int, height: int, rnd: random.Random, n: int = 8,
) -> List[List[float]]:
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    rx, ry = max(2.0, (x2 - x1) / 2.0), max(2.0, (y2 - y1) / 2.0)
    pts: List[List[float]] = []
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        jitter = rnd.uniform(0.90, 1.0)
        px = _clamp(cx + math.cos(ang) * rx * jitter, 0.0, float(width))
        py = _clamp(cy + math.sin(ang) * ry * jitter, 0.0, float(height))
        pts.append([round(px, 1), round(py, 1)])
    return pts


def _bbox_of(points: List[List[float]]) -> List[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


# ---------------------------------------------------------------------- #
# 真实 SAM2 引擎适配（ultralytics，others/yolo 环境；失败回退 Mock）
# ---------------------------------------------------------------------- #
_SAM_MODEL_CACHE: Dict[str, Any] = {}
_SAM_INSTALL_HINT = "python -m envmanger install others/yolo"


def _to_plain(value: Any) -> Any:
    cur = value
    for attr in ("cpu", "detach", "numpy", "tolist"):
        if hasattr(cur, attr):
            try:
                cur = getattr(cur, attr)()
            except Exception:  # noqa: BLE001
                pass
    return cur


def _points_from_any(raw: Any) -> List[List[float]]:
    raw = _to_plain(raw)
    pts: List[List[float]] = []
    if isinstance(raw, (list, tuple)):
        for p in raw:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    pts.append([float(p[0]), float(p[1])])
                except (TypeError, ValueError):
                    continue
    return pts


def _convex_hull(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _mask_to_polygon(mask_like: Any) -> Optional[List[List[float]]]:
    """掩码转外轮廓多边形（优先 numpy 边界点 + 凸包；环境无 numpy 时返回 None）。"""
    try:
        import numpy as np  # type: ignore
    except ImportError:
        return None
    cur = mask_like
    if hasattr(cur, "cpu"):
        try:
            cur = cur.cpu()
        except Exception:  # noqa: BLE001
            pass
    if hasattr(cur, "numpy"):
        try:
            cur = cur.numpy()
        except Exception:  # noqa: BLE001
            pass
    try:
        arr = np.asarray(cur)
        if arr.ndim == 3:
            arr = arr[0]
        binary = arr > 0.5
        padded = np.pad(binary, 1)
        interior = (
            padded[1:-1, 1:-1] & padded[:-2, 1:-1]
            & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
        )
        ys, xs = np.nonzero(binary & ~interior)
        if xs.size == 0:
            return None
        pts = [(float(x), float(y)) for y, x in zip(ys.tolist(), xs.tolist())]
        hull = _convex_hull(pts)
        if len(hull) < 3:
            return None
        return [[round(x, 1), round(y, 1)] for x, y in hull]
    except Exception:  # noqa: BLE001
        return None


def _load_sam_model(path: str):
    ensure_engine_environment("others/yolo", _SAM_INSTALL_HINT)
    try:
        from ultralytics import SAM
    except ImportError as exc:
        raise EngineUnavailable(
            "未安装 ultralytics（SAM 运行环境）。"
            f"请执行：{_SAM_INSTALL_HINT}"
        ) from exc
    cached = _SAM_MODEL_CACHE.get(path)
    if cached is not None:
        return cached
    try:
        model = SAM(path)
    except Exception as exc:  # noqa: BLE001
        raise EngineUnavailable(f"加载 SAM2 权重失败：{exc}") from exc
    _SAM_MODEL_CACHE[path] = model
    return model


def _real_sam_segment(
    spec: Dict[str, str],
    sample_path: str,
    width: int,
    height: int,
    points: List[Tuple[float, float, int]],
    box: Optional[List[float]],
) -> Dict[str, Any]:
    info = model_info("sam", spec["file"])
    if not info["installed"]:
        raise EngineUnavailable(
            f"缺少 SAM 权重 {spec['file']}，请通过模型下载中心下载到 backend/model_zoo/sam/"
        )
    if not sample_path or not os.path.isfile(sample_path):
        raise ValueError(f"样本图片不存在：{sample_path}")
    model = _load_sam_model(str(info["path"]))
    try:
        from PIL import Image
        with Image.open(sample_path) as im:
            image = im.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"无法读取样本图片：{sample_path}（{exc}）") from exc
    kwargs: Dict[str, Any] = {"verbose": False, "save": False}
    if points:
        kwargs["points"] = [[x, y] for x, y, _lab in points]
        kwargs["labels"] = [lab for _x, _y, lab in points]
    if box:
        kwargs["bboxes"] = [list(box)]
    try:
        results = model.predict(image, **kwargs)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"SAM 推理失败：{exc}") from exc
    if not results:
        raise RuntimeError("SAM 未返回结果")
    result = results[0]
    polygon: Optional[List[List[float]]] = None
    masks = getattr(result, "masks", None)
    if masks is not None:
        xy = getattr(masks, "xy", None)
        if xy is not None:
            xy_plain = _to_plain(xy)
            if isinstance(xy_plain, (list, tuple)) and xy_plain:
                first = xy_plain[0]
                if (
                    isinstance(first, (list, tuple))
                    and first
                    and isinstance(first[0], (list, tuple))
                ):
                    pts = _points_from_any(first)
                else:
                    pts = _points_from_any(xy_plain)
                if len(pts) >= 3:
                    polygon = pts
        if polygon is None:
            data = getattr(masks, "data", None)
            if data is not None:
                polygon = _mask_to_polygon(data)
    if polygon is None or len(polygon) < 3:
        raise RuntimeError("SAM 未返回有效掩码多边形")
    polygon = [
        [_clamp(float(p[0]), 0.0, float(width)), _clamp(float(p[1]), 0.0, float(height))]
        for p in polygon
    ]
    conf = 0.9
    boxes = getattr(result, "boxes", None)
    if boxes is not None:
        confs = _to_plain(getattr(boxes, "conf", None))
        if isinstance(confs, (list, tuple)) and confs:
            try:
                conf = float(confs[0])
            except (TypeError, ValueError):
                pass
    return {
        "polygon": [[round(p[0], 1), round(p[1], 1)] for p in polygon],
        "bbox": [round(v, 1) for v in _bbox_of(polygon)],
        "confidence": round(conf, 4),
        "model": spec["id"],
        "engine": "sam2",
        "fallback_reason": "",
    }


def segment(
    sample_path: str,
    width: int,
    height: int,
    model_id: str,
    points: List[List[float]],
    box: Optional[List[float]] = None,
    engine: str = "auto",
) -> Dict[str, Any]:
    """根据点/框提示返回多边形分割结果（真实 SAM2 优先，不可用回退 Mock）。

    坐标均为原图像素坐标；engine=mock 强制 Mock，engine=auto 先尝试真实权重/SAM 环境。
    """
    spec = get_sam_model(model_id)
    if width <= 0 or height <= 0:
        raise ValueError("样本尺寸无效，无法分割")
    parsed: List[Tuple[float, float, int]] = []
    for p in points or []:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        label = int(p[2]) if len(p) >= 3 and p[2] is not None else 1
        parsed.append((
            _clamp(float(p[0]), 0.0, float(width)),
            _clamp(float(p[1]), 0.0, float(height)),
            1 if label else 0,
        ))

    prompt_box: Optional[Tuple[float, float, float, float]] = None
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        bx1, by1, bx2, by2 = [float(v) for v in box[:4]]
        x1, x2 = sorted((_clamp(bx1, 0.0, float(width)), _clamp(bx2, 0.0, float(width))))
        y1, y2 = sorted((_clamp(by1, 0.0, float(height)), _clamp(by2, 0.0, float(height))))
        if x2 - x1 >= 4.0 and y2 - y1 >= 4.0:
            prompt_box = (x1, y1, x2, y2)

    if prompt_box is None:
        positives = [(x, y) for x, y, lab in parsed if lab]
        if not positives:
            raise ValueError("请先在图像上点选目标或拖框提示")
        xs = [p[0] for p in positives]
        ys = [p[1] for p in positives]
        margin = max(16.0, min(width, height) * 0.10)
        x1 = _clamp(min(xs) - margin, 0.0, float(width))
        y1 = _clamp(min(ys) - margin, 0.0, float(height))
        x2 = _clamp(max(xs) + margin, 0.0, float(width))
        y2 = _clamp(max(ys) + margin, 0.0, float(height))
        if x2 - x1 < 8.0:
            x1 = _clamp(x1 - 4.0, 0.0, float(width))
            x2 = _clamp(x2 + 4.0, 0.0, float(width))
        if y2 - y1 < 8.0:
            y1 = _clamp(y1 - 4.0, 0.0, float(height))
            y2 = _clamp(y2 + 4.0, 0.0, float(height))
        prompt_box = (x1, y1, x2, y2)

    engine_req = str(engine or "auto").strip().lower()
    fallback_reason = ""
    if engine_req != "mock":
        try:
            return _real_sam_segment(
                spec, sample_path, width, height, parsed,
                list(prompt_box) if prompt_box else None,
            )
        except Exception as exc:  # noqa: BLE001 - 真实引擎失败回退 Mock
            fallback_reason = str(exc) or exc.__class__.__name__

    seed_text = (
        f"{sample_path}|{spec['id']}|{prompt_box}|"
        + ",".join(f"{x:.1f}:{y:.1f}:{lab}" for x, y, lab in parsed)
    )
    rnd = random.Random(seed_text)
    x1, y1, x2, y2 = prompt_box
    polygon = _ellipse_polygon(x1, y1, x2, y2, width, height, rnd)
    return {
        "polygon": polygon,
        "bbox": [round(v, 1) for v in _bbox_of(polygon)],
        "confidence": round(rnd.uniform(0.82, 0.97), 4),
        "model": spec["id"],
        "engine": "mock",
        "fallback_reason": fallback_reason,
    }
