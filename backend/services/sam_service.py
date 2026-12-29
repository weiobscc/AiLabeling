"""交互式辅助分割（SAM 2.1）服务。

当前为确定性 Mock：根据点/框提示在图像范围内生成贴合提示范围的多边形；
真实 SAM 2.1 引擎接入时，从 backend/model_zoo/sam/ 加载权重，
对外接口保持不变。
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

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


def segment(
    sample_path: str,
    width: int,
    height: int,
    model_id: str,
    points: List[List[float]],
    box: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """根据点/框提示返回多边形分割结果（Mock，坐标为原图像素坐标）。"""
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
    }
