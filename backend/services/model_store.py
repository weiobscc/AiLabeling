"""统一模型仓库目录管理：推理/预训练权重统一存放在 backend/model_zoo/。

约定：
    backend/model_zoo/
    ├── sam/          # SAM 2.1 系列交互式分割权重（Tiny / Small / Base+ / Large）
    ├── yolo/         # YOLO 官方预训练权重
    └── paddleocr/    # PaddleOCR 检测/识别权重
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

MODEL_ROOT = Path(__file__).resolve().parent.parent / "model_zoo"
MODEL_CATEGORIES = ("sam", "yolo", "paddleocr")


def ensure_model_dirs() -> Path:
    """确保模型仓库及分类子目录存在，返回仓库根目录。"""
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    for name in MODEL_CATEGORIES:
        (MODEL_ROOT / name).mkdir(parents=True, exist_ok=True)
    return MODEL_ROOT


def category_dir(category: str) -> Path:
    if category not in MODEL_CATEGORIES:
        raise ValueError(f"未知模型分类：{category}")
    return ensure_model_dirs() / category


def model_path(category: str, filename: str) -> Path:
    return category_dir(category) / filename


def model_exists(category: str, filename: str) -> bool:
    return model_path(category, filename).is_file()


def list_model_files(category: str) -> List[str]:
    root = category_dir(category)
    return sorted(
        p.name for p in root.iterdir()
        if p.is_file() and not p.name.startswith(".")
    )


def model_info(category: str, filename: str) -> Dict[str, object]:
    path = model_path(category, filename)
    return {"path": str(path), "installed": path.is_file()}
