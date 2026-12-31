"""统一推理引擎层：Mock / YOLO (ultralytics) / PaddleOCR。

设计约定：
    - 重型依赖（ultralytics / paddleocr / torch）全部惰性导入，未安装环境不影响启动；
    - 环境缺失、权重加载失败抛出 EngineUnavailable，由调用方决定回退 Mock 还是报错；
    - 引擎输入统一为 PIL.Image（Mock 可仅用尺寸），输出统一为 DetectionResult 列表；
    - 当前任务到引擎映射：detect/segment/obb/pose/classify -> YOLO；ocr -> PaddleOCR。
"""
from __future__ import annotations

import importlib.util
import math
import os
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.schemas import DetectionResult
from backend.services.model_store import category_dir, model_path
from backend.tools_registry import INFERENCE_TASKS

MOCK_ENGINE = "mock"
YOLO_TASKS = ("detect", "segment", "obb", "pose", "classify")
PADDLEOCR_TASKS = ("ocr",)
ENGINE_IDS = ("mock", "yolo", "paddleocr")

_MOCK_LABELS = ["person", "dog", "cat", "car", "truck", "bicycle", "bird", "chair"]
_MOCK_TEXTS = ["hello", "PLC-01", "2026-12", "SAMPLE", "检测文本"]


class EngineUnavailable(RuntimeError):
    """真实推理引擎不可用（缺环境 / 缺依赖 / 权重加载失败），附带明确提示。"""


# ---------------------------------------------------------------------- #
# Mock 引擎（确定性输出，按任务返回对应标注类型）
# ---------------------------------------------------------------------- #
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


def _mock_detect(width: int, height: int, seed_text: str, conf_threshold: float) -> List[DetectionResult]:
    if width <= 0 or height <= 0:
        return []
    rnd = random.Random(seed_text or "mock")
    return [
        DetectionResult(label=label, bbox=box, confidence=round(conf, 4), ann_type="rect")
        for label, box, conf in _random_boxes(width, height, rnd, conf_threshold)
    ]


def _mock_segment(width: int, height: int, seed_text: str, conf_threshold: float) -> List[DetectionResult]:
    if width <= 0 or height <= 0:
        return []
    rnd = random.Random(seed_text or "seg-mock")
    results = []
    for label, (x1, y1, x2, y2), conf in _random_boxes(width, height, rnd, conf_threshold):
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        poly = [[cx, y1], [x2, cy], [cx, y2], [x1, cy]]
        results.append(DetectionResult(
            label=label, bbox=[x1, y1, x2, y2], confidence=round(conf, 4),
            coords=poly, ann_type="poly",
        ))
    return results


def _mock_obb(width: int, height: int, seed_text: str, conf_threshold: float) -> List[DetectionResult]:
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
            label=label, bbox=_bbox_of(pts), confidence=round(conf, 4),
            coords=pts, ann_type="obb",
        ))
    return results


def _mock_pose(width: int, height: int, seed_text: str, conf_threshold: float) -> List[DetectionResult]:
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
            label=label, bbox=_bbox_of(pts), confidence=round(conf, 4),
            coords=pts, ann_type="keypoint",
        ))
    return results


def _mock_classify(width: int, height: int, seed_text: str, conf_threshold: float) -> List[DetectionResult]:
    if width <= 0 or height <= 0:
        return []
    rnd = random.Random(seed_text or "cls-mock")
    conf = rnd.uniform(0.42, 0.96)
    if conf < conf_threshold:
        return []
    return [DetectionResult(
        label=rnd.choice(_MOCK_LABELS), bbox=[], confidence=round(conf, 4),
        coords=[], ann_type="cls",
    )]


def _mock_ocr(width: int, height: int, seed_text: str, conf_threshold: float) -> List[DetectionResult]:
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
            label="text", bbox=[x, y, x + w, y + h], confidence=round(conf, 4),
            coords=quad, ann_type="ocr_quad", text=rnd.choice(_MOCK_TEXTS),
        ))
    return results


MOCK_GENERATORS: Dict[str, Callable[[int, int, str, float], List[DetectionResult]]] = {
    "detect": _mock_detect,
    "segment": _mock_segment,
    "obb": _mock_obb,
    "pose": _mock_pose,
    "classify": _mock_classify,
    "ocr": _mock_ocr,
}


# ---------------------------------------------------------------------- #
# 工具函数
# ---------------------------------------------------------------------- #
def _to_plain(value: Any) -> Any:
    if value is None:
        return None
    cur = value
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
    if hasattr(cur, "tolist"):
        try:
            cur = cur.tolist()
        except Exception:  # noqa: BLE001
            pass
    return cur


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(_to_plain(value))
    except (TypeError, ValueError):
        return default


def _points_list(raw: Any) -> List[List[float]]:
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


def ensure_engine_environment(env_name: str, install_hint: str) -> None:
    """按需激活 envmanger 隔离环境（不自动安装，缺失时给出明确提示）。"""
    try:
        from envmanger.envmanger import ensure_environment
        ensure_environment(env_name, auto_install=False, quiet=True)
    except Exception as exc:  # noqa: BLE001
        raise EngineUnavailable(
            f"缺少 {env_name} 依赖环境：{exc}。请先执行：{install_hint}"
        ) from exc


# ---------------------------------------------------------------------- #
# Mock 引擎
# ---------------------------------------------------------------------- #
class MockInferenceEngine:
    name = MOCK_ENGINE
    label = "Mock 演示引擎"

    def predict(
        self,
        image,
        *,
        task: str,
        model: str,
        conf: float,
        iou: float = 0.5,
        sample_path: str = "",
        width: int = 0,
        height: int = 0,
    ) -> List[DetectionResult]:
        if task not in MOCK_GENERATORS:
            raise ValueError(f"未知推理任务：{task}")
        if image is not None:
            try:
                width, height = image.size
            except Exception:  # noqa: BLE001
                pass
        return MOCK_GENERATORS[task](
            int(width), int(height), f"{sample_path}:{model}:{task}", float(conf)
        )


# ---------------------------------------------------------------------- #
# YOLO 引擎（ultralytics，others/yolo 环境）
# ---------------------------------------------------------------------- #
_YOLO_MODEL_CACHE: Dict[str, Any] = {}


class YoloInferenceEngine:
    name = "yolo"
    label = "YOLO (ultralytics)"
    install_hint = "python -m envmanger install others/yolo"

    def _ensure_env(self) -> None:
        ensure_engine_environment("others/yolo", self.install_hint)

    def _resolve_model(self, model: str) -> str:
        raw = str(model or "yolov8n").strip() or "yolov8n"
        if os.path.isfile(raw):
            return os.path.abspath(raw)
        candidates = [raw]
        if not raw.lower().endswith((".pt", ".onnx", ".engine", ".torchscript")):
            candidates.append(raw + ".pt")
        for name in candidates:
            try:
                p = model_path("yolo", name)
            except Exception:  # noqa: BLE001
                break
            if p.is_file():
                return str(p)
        return raw

    def _get_model(self, model: str):
        self._ensure_env()
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise EngineUnavailable(
                "未安装 ultralytics（YOLO 推理环境）。"
                f"请执行：{self.install_hint}"
            ) from exc
        path = self._resolve_model(model)
        cached = _YOLO_MODEL_CACHE.get(path)
        if cached is not None:
            return cached
        try:
            loaded = YOLO(path)
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable(
                f"加载 YOLO 模型失败：{model}（{exc}）。"
                "请确认权重位于 backend/model_zoo/yolo/ 或可联网下载预训练模型"
            ) from exc
        _YOLO_MODEL_CACHE[path] = loaded
        return loaded

    @staticmethod
    def _label_name(result: Any, model_obj: Any, cls_id: Any) -> str:
        names = getattr(result, "names", None) or getattr(model_obj, "names", None) or {}
        try:
            key = int(_as_float(cls_id, 0))
        except (TypeError, ValueError):
            key = 0
        if isinstance(names, dict):
            if key in names:
                return str(names[key])
            if str(key) in names:
                return str(names[str(key)])
            return str(key)
        if isinstance(names, (list, tuple)) and 0 <= key < len(names):
            return str(names[key])
        return str(key)

    def _predict_detect(self, result: Any, model_obj: Any) -> List[DetectionResult]:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        xyxy = _to_plain(getattr(boxes, "xyxy", None)) or []
        confs = _to_plain(getattr(boxes, "conf", None)) or []
        clss = _to_plain(getattr(boxes, "cls", None)) or []
        out: List[DetectionResult] = []
        for i, box in enumerate(xyxy):
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            bbox = [float(v) for v in box[:4]]
            out.append(DetectionResult(
                label=self._label_name(result, model_obj, clss[i] if i < len(clss) else 0),
                bbox=bbox,
                confidence=round(_as_float(confs[i] if i < len(confs) else 0.0), 4),
                coords=bbox,
                ann_type="rect",
            ))
        return out

    def _predict_segment(self, result: Any, model_obj: Any) -> List[DetectionResult]:
        masks = getattr(result, "masks", None)
        boxes = getattr(result, "boxes", None)
        if masks is None:
            return []
        try:
            polys_raw = _to_plain(masks.xy)
        except Exception:  # noqa: BLE001
            try:
                polys_raw = _to_plain(getattr(masks, "xy", None))
            except Exception:  # noqa: BLE001
                polys_raw = None
        if not isinstance(polys_raw, (list, tuple)):
            return []
        confs = _to_plain(getattr(boxes, "conf", None)) or [] if boxes is not None else []
        clss = _to_plain(getattr(boxes, "cls", None)) or [] if boxes is not None else []
        out: List[DetectionResult] = []
        for i, poly_raw in enumerate(polys_raw):
            pts = _points_list(poly_raw)
            if len(pts) < 3:
                continue
            out.append(DetectionResult(
                label=self._label_name(result, model_obj, clss[i] if i < len(clss) else 0),
                bbox=[round(v, 3) for v in _bbox_of(pts)],
                confidence=round(_as_float(confs[i] if i < len(confs) else 0.0), 4),
                coords=pts,
                ann_type="poly",
            ))
        return out

    def _predict_obb(self, result: Any, model_obj: Any) -> List[DetectionResult]:
        obb = getattr(result, "obb", None)
        if obb is None:
            return []
        polys_raw = _to_plain(getattr(obb, "xyxyxyxy", None))
        if not isinstance(polys_raw, (list, tuple)):
            return []
        confs = _to_plain(getattr(obb, "conf", None)) or []
        clss = _to_plain(getattr(obb, "cls", None)) or []
        out: List[DetectionResult] = []
        for i, poly_raw in enumerate(polys_raw):
            pts = _points_list(poly_raw)
            if len(pts) < 4:
                continue
            pts = pts[:4]
            out.append(DetectionResult(
                label=self._label_name(result, model_obj, clss[i] if i < len(clss) else 0),
                bbox=[round(v, 3) for v in _bbox_of(pts)],
                confidence=round(_as_float(confs[i] if i < len(confs) else 0.0), 4),
                coords=pts,
                ann_type="obb",
            ))
        return out

    def _predict_pose(self, result: Any, model_obj: Any) -> List[DetectionResult]:
        kps = getattr(result, "keypoints", None)
        if kps is None:
            return []
        xy_raw = _to_plain(getattr(kps, "xy", None)) or []
        kconf_raw = _to_plain(getattr(kps, "conf", None))
        boxes = getattr(result, "boxes", None)
        xyxy = _to_plain(getattr(boxes, "xyxy", None)) or [] if boxes is not None else []
        confs = _to_plain(getattr(boxes, "conf", None)) or [] if boxes is not None else []
        clss = _to_plain(getattr(boxes, "cls", None)) or [] if boxes is not None else []
        out: List[DetectionResult] = []
        for i, pts_raw in enumerate(xy_raw):
            pts = _points_list(pts_raw)
            if not pts:
                continue
            if i < len(xyxy) and isinstance(xyxy[i], (list, tuple)) and len(xyxy[i]) >= 4:
                bbox = [float(v) for v in xyxy[i][:4]]
            else:
                bbox = [round(v, 3) for v in _bbox_of(pts)]
            vis: List[int] = []
            if isinstance(kconf_raw, (list, tuple)) and i < len(kconf_raw):
                for c in (kconf_raw[i] or []):
                    score = _as_float(c, 0.0)
                    vis.append(2 if score >= 0.25 else (1 if score > 0.05 else 0))
            while len(vis) < len(pts):
                vis.append(2)
            out.append(DetectionResult(
                label=self._label_name(result, model_obj, clss[i] if i < len(clss) else 0),
                bbox=bbox,
                confidence=round(_as_float(confs[i] if i < len(confs) else 0.0), 4),
                coords=pts,
                ann_type="keypoint",
                meta={"bbox": bbox, "visibility": vis[:len(pts)]},
            ))
        return out

    def _predict_classify(self, result: Any, model_obj: Any) -> List[DetectionResult]:
        probs = getattr(result, "probs", None)
        if probs is None:
            return []
        top1 = int(_as_float(getattr(probs, "top1", 0), 0.0))
        topconf = _as_float(getattr(probs, "top1conf", 0.0), 0.0)
        return [DetectionResult(
            label=self._label_name(result, model_obj, top1),
            bbox=[],
            confidence=round(topconf, 4),
            coords=[],
            ann_type="cls",
        )]

    def predict(
        self,
        image,
        *,
        task: str,
        model: str,
        conf: float,
        iou: float = 0.5,
        sample_path: str = "",
        width: int = 0,
        height: int = 0,
    ) -> List[DetectionResult]:
        if task not in YOLO_TASKS:
            raise ValueError(f"YOLO 引擎不支持任务：{task}")
        model_obj = self._get_model(model)
        try:
            results = model_obj.predict(
                image, conf=float(conf), iou=float(iou), verbose=False, save=False
            )
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable(f"YOLO 推理失败：{exc}") from exc
        if not results:
            return []
        result = results[0]
        handler = {
            "detect": self._predict_detect,
            "segment": self._predict_segment,
            "obb": self._predict_obb,
            "pose": self._predict_pose,
            "classify": self._predict_classify,
        }[task]
        return handler(result, model_obj)


# ---------------------------------------------------------------------- #
# PaddleOCR 引擎（others/paddleocr 环境）
# ---------------------------------------------------------------------- #
_PADDLE_ENGINE_CACHE: Dict[str, Any] = {}


def _try_ocr_line(obj: Any) -> Optional[Tuple[List[List[float]], str, float]]:
    if not isinstance(obj, (list, tuple)) or len(obj) < 2:
        return None
    box, rec = obj[0], obj[1]
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    pts = _points_list(box)
    if len(pts) < 4:
        return None
    if isinstance(rec, (list, tuple)) and len(rec) >= 1:
        text = str(rec[0] if rec[0] is not None else "")
        score = _as_float(rec[1], 0.0) if len(rec) > 1 else 1.0
        return pts[:4], text, score
    return None


def _parse_paddle_lines(raw: Any) -> List[Tuple[List[List[float]], str, float]]:
    lines: List[Tuple[List[List[float]], str, float]] = []
    seen = set()

    def append(pts: List[List[float]], text: str, score: float) -> None:
        if len(pts) < 4:
            return
        key = (tuple(round(v, 2) for p in pts[:4] for v in p), text)
        if key in seen:
            return
        seen.add(key)
        lines.append((pts[:4], text, score))

    def append_dict(data: Any) -> bool:
        if not isinstance(data, dict):
            return False
        res = data.get("res") if isinstance(data.get("res"), dict) else data
        texts = res.get("rec_texts")
        polys = res.get("dt_polys") or res.get("dt_polys_list")
        scores = res.get("rec_scores")
        if not isinstance(texts, (list, tuple)) or not isinstance(polys, (list, tuple)):
            return False
        for i, text in enumerate(texts):
            if i >= len(polys):
                continue
            pts = _points_list(_to_plain(polys[i]))
            score = _as_float(scores[i], 0.0) if isinstance(scores, (list, tuple)) and i < len(scores) else 0.0
            append(pts, str(text or ""), score)
        return True

    def walk(node: Any, depth: int = 0) -> None:
        if node is None or depth > 10:
            return
        if isinstance(node, dict):
            if append_dict(node):
                return
            for key in ("res", "result", "results"):
                if key in node:
                    walk(node[key], depth + 1)
            return
        if isinstance(node, (list, tuple)):
            line = _try_ocr_line(node)
            if line is not None:
                append(*line)
                return
            for item in node:
                walk(item, depth + 1)
            return
        json_attr = getattr(node, "json", None)
        if json_attr is not None:
            try:
                data = json_attr() if callable(json_attr) else json_attr
            except Exception:  # noqa: BLE001
                data = None
            if isinstance(data, dict):
                if append_dict(data):
                    return
                walk(data.get("res", data), depth + 1)
                return
        # v3 结果对象属性
        texts = getattr(node, "rec_texts", None)
        polys = getattr(node, "dt_polys", None)
        scores = getattr(node, "rec_scores", None)
        if isinstance(texts, (list, tuple)) and isinstance(polys, (list, tuple)):
            for i, text in enumerate(texts):
                if i >= len(polys):
                    continue
                pts = _points_list(_to_plain(polys[i]))
                score = _as_float(scores[i], 0.0) if isinstance(scores, (list, tuple)) and i < len(scores) else 0.0
                append(pts, str(text or ""), score)

    walk(raw)
    return lines


class PaddleOCREngine:
    name = "paddleocr"
    label = "PaddleOCR"
    install_hint = "python -m envmanger install others/paddleocr"

    def _ensure_env(self) -> None:
        ensure_engine_environment("others/paddleocr", self.install_hint)

    def _get_engine(self, model: str):
        self._ensure_env()
        try:
            import paddleocr
        except ImportError as exc:
            raise EngineUnavailable(
                "未安装 paddleocr（PaddleOCR 推理环境）。"
                f"请执行：{self.install_hint}"
            ) from exc
        cls = getattr(paddleocr, "PaddleOCR", None)
        if cls is None:
            try:
                from paddleocr import PaddleOCR as cls  # type: ignore
            except Exception as exc:  # noqa: BLE001
                raise EngineUnavailable(
                    f"paddleocr 版本缺少 PaddleOCR 类：{exc}"
                ) from exc
        key = str(model or "PP-OCRv5")
        cached = _PADDLE_ENGINE_CACHE.get(key)
        if cached is not None:
            return cached
        attempts: List[Dict[str, Any]] = []
        if key.upper().startswith("PP-OCR"):
            attempts.append({
                "lang": "ch", "use_angle_cls": True, "show_log": False,
                "ocr_version": key,
            })
        attempts.extend([
            {"lang": "ch", "use_angle_cls": True, "show_log": False},
            {"lang": "ch"},
            {},
        ])
        last_exc: Optional[Exception] = None
        for kwargs in attempts:
            try:
                engine = cls(**kwargs)
            except TypeError as exc:
                last_exc = exc
                continue
            except Exception as exc:  # noqa: BLE001
                raise EngineUnavailable(
                    f"加载 PaddleOCR 模型失败（{key}）：{exc}"
                ) from exc
            else:
                _PADDLE_ENGINE_CACHE[key] = engine
                return engine
        raise EngineUnavailable(
            f"加载 PaddleOCR 失败（{key}）：{last_exc}"
        )

    def predict(
        self,
        image,
        *,
        task: str,
        model: str,
        conf: float,
        iou: float = 0.5,
        sample_path: str = "",
        width: int = 0,
        height: int = 0,
    ) -> List[DetectionResult]:
        if task not in PADDLEOCR_TASKS:
            raise ValueError("PaddleOCR 引擎仅支持 OCR 任务")
        if image is None:
            raise ValueError("PaddleOCR 需要图像输入")
        engine = self._get_engine(model)
        temp_path = ""
        try:
            import numpy as np  # type: ignore
            try:
                rgb = image.convert("RGB") if getattr(image, "mode", "RGB") != "RGB" else image
                arr = np.array(rgb)
                arr_source = arr[:, :, ::-1].copy()
            except Exception as exc:  # noqa: BLE001
                raise EngineUnavailable(f"PaddleOCR 图像预处理失败：{exc}") from exc
        except ImportError:
            # 无 numpy 时退回临时图片文件路径（PaddleOCR 同样支持路径输入）
            try:
                import tempfile
                tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                tmp.close()
                rgb = image.convert("RGB") if getattr(image, "mode", "RGB") != "RGB" else image
                rgb.save(tmp.name)
                temp_path = tmp.name
                arr_source = temp_path
            except Exception as exc:  # noqa: BLE001
                raise EngineUnavailable(f"PaddleOCR 图像预处理失败：{exc}") from exc
        try:
            raw = None
            last_exc: Optional[Exception] = None
            calls = []
            if hasattr(engine, "ocr"):
                calls.append(lambda: engine.ocr(arr_source, cls=True))
                calls.append(lambda: engine.ocr(arr_source))
            if hasattr(engine, "predict"):
                calls.append(lambda: engine.predict(arr_source))
            for call in calls:
                try:
                    raw = call()
                    break
                except TypeError as exc:
                    last_exc = exc
                    continue
                except Exception as exc:  # noqa: BLE001
                    raise EngineUnavailable(f"PaddleOCR 推理失败：{exc}") from exc
        finally:
            if temp_path:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
        if raw is None:
            if last_exc is not None:
                raise EngineUnavailable(f"PaddleOCR 推理失败：{last_exc}")
            raise EngineUnavailable("PaddleOCR 实例缺少 ocr/predict 方法")
        out: List[DetectionResult] = []
        threshold = float(conf if conf is not None else 0.45)
        for pts, text, score in _parse_paddle_lines(raw):
            if score and score < threshold:
                continue
            out.append(DetectionResult(
                label="text",
                bbox=[round(v, 3) for v in _bbox_of(pts)],
                confidence=round(float(score or 0.0), 4),
                coords=pts,
                ann_type="ocr_quad",
                text=text,
            ))
        return out


# ---------------------------------------------------------------------- #
# 引擎注册与可用性探测
# ---------------------------------------------------------------------- #
_ENGINE_INSTANCES: Dict[str, Any] = {
    MOCK_ENGINE: MockInferenceEngine(),
    "yolo": YoloInferenceEngine(),
    "paddleocr": PaddleOCREngine(),
}


def get_engine(name: str):
    key = str(name or MOCK_ENGINE).strip().lower() or MOCK_ENGINE
    if key not in _ENGINE_INSTANCES:
        raise ValueError(f"未知推理引擎：{name}")
    return _ENGINE_INSTANCES[key]


def validate_engine_name(value: str) -> str:
    key = str(value or MOCK_ENGINE).strip().lower() or MOCK_ENGINE
    if key not in ("auto", "mock", "yolo", "paddleocr"):
        raise ValueError(f"未知推理引擎：{value}")
    return key


def resolve_engine(requested_engine: str, task: str) -> str:
    """把 auto/mock/显式引擎解析为具体执行引擎（不检查环境可用性）。"""
    req = validate_engine_name(requested_engine)
    if req == "mock":
        return MOCK_ENGINE
    if req == "auto":
        if task in YOLO_TASKS:
            return "yolo"
        if task in PADDLEOCR_TASKS:
            return "paddleocr"
        raise ValueError(f"未知推理任务：{task}")
    if req == "yolo":
        if task not in YOLO_TASKS:
            raise ValueError(f"YOLO 引擎不支持任务：{task}")
        return "yolo"
    if req == "paddleocr":
        if task not in PADDLEOCR_TASKS:
            raise ValueError("PaddleOCR 引擎仅支持 OCR 任务")
        return "paddleocr"
    return req


def default_engine_for_task(task: str) -> str:
    if task in YOLO_TASKS:
        return "yolo"
    if task in PADDLEOCR_TASKS:
        return "paddleocr"
    return MOCK_ENGINE


def probe_engine(name: str) -> Dict[str, Any]:
    """探测引擎环境是否可用（不加载权重），返回 {id,label,available,hint}。"""
    key = str(name or "").strip().lower()
    if key == MOCK_ENGINE:
        return {
            "id": MOCK_ENGINE,
            "label": MockInferenceEngine.label,
            "available": True,
            "hint": "无需环境依赖，输出确定性 Mock 结果（演示/测试）",
            "tasks": list(INFERENCE_TASKS.keys()),
        }
    if key == "yolo":
        try:
            ensure_engine_environment("others/yolo", YoloInferenceEngine.install_hint)
            if importlib.util.find_spec("ultralytics") is None:
                raise EngineUnavailable(
                    "未找到 ultralytics 模块，请执行："
                    f"{YoloInferenceEngine.install_hint}"
                )
            return {
                "id": "yolo",
                "label": YoloInferenceEngine.label,
                "available": True,
                "hint": "环境就绪（权重位于 backend/model_zoo/yolo/ 或使用预训练模型）",
                "tasks": list(YOLO_TASKS),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "id": "yolo",
                "label": YoloInferenceEngine.label,
                "available": False,
                "hint": str(exc),
                "tasks": list(YOLO_TASKS),
            }
    if key == "paddleocr":
        try:
            ensure_engine_environment(
                "others/paddleocr", PaddleOCREngine.install_hint
            )
            if importlib.util.find_spec("paddleocr") is None:
                raise EngineUnavailable(
                    "未找到 paddleocr 模块，请执行："
                    f"{PaddleOCREngine.install_hint}"
                )
            return {
                "id": "paddleocr",
                "label": PaddleOCREngine.label,
                "available": True,
                "hint": "环境就绪（det+rec 输出四点框与识别文本）",
                "tasks": list(PADDLEOCR_TASKS),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "id": "paddleocr",
                "label": PaddleOCREngine.label,
                "available": False,
                "hint": str(exc),
                "tasks": list(PADDLEOCR_TASKS),
            }
    raise KeyError(f"未知推理引擎：{name}")


def engine_status() -> List[Dict[str, Any]]:
    return [probe_engine(eid) for eid in ENGINE_IDS]
