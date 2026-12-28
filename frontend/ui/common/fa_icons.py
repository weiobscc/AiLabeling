"""本地 SVG 图标加载助手（Lucide Icons，ISC License）。

图标资源随项目保存在 ``frontend/resources/icons``，按需着色渲染为 QPixmap /
QIcon，离线可用。保留 ``fa_icon`` 名称兼容旧调用，同时提供工具/分类图标映射。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict

from PyQt6.QtCore import QByteArray, QRectF, Qt
from PyQt6.QtGui import QIcon, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer

RESOURCES_ROOT = Path(__file__).resolve().parents[2] / "resources"
ICON_DIR = RESOURCES_ROOT / "icons"
LOGO_PATH = RESOURCES_ROOT / "logo.svg"

# 旧 Font Awesome 名 → Lucide 名（兼容既有调用）
_ALIASES: Dict[str, str] = {
    "hand-pointer": "mouse-pointer-2",
    "rectangle-list": "scan-text",
    "object-ungroup": "rotate-3d",
    "circle-dot": "crosshair",
    "list-alt": "list-checks",
    "draw-polygon": "pentagon",
    "square-caret-left": "panel-right-open",
    "square-caret-right": "panel-right-close",
    "angle-up": "chevron-up",
    "angle-down": "chevron-down",
    "square-minus": "zoom-out",
    "square-plus": "zoom-in",
    "expand": "maximize",
}

# 分类 → (图标名, 主题色)
CATEGORY_ICONS: Dict[str, str] = {
    "基础标注": "mouse-pointer-2",
    "辅助标注": "sparkles",
    "视图工具": "eye",
    "检测": "target",
    "分割": "lasso",
    "分类": "tags",
    "关键点": "crosshair",
    "OCR": "scan-text",
    "引擎": "cpu",
    "基座": "blocks",
    "几何变换": "ruler",
    "颜色变换": "palette",
    "滤波": "wind",
    "数据源": "folder-open",
    "导出": "package",
    "训练": "rocket",
}

GROUP_ICONS: Dict[str, str] = {
    "通用工具": "wrench",
    "预处理工具": "sliders-horizontal",
    "YOLO工具": "target",
    "Paddle工具": "scan-text",
    "系统": "cpu",
}

TOOL_ICONS: Dict[str, str] = {
    "image_loader": "folder-open",
    "rect_label": "square",
    "polygon_label": "pentagon",
    "ocr_label": "scan-text",
    "preprocess_resize": "scaling",
    "preprocess_rotate": "rotate-cw",
    "preprocess_gray": "contrast",
    "preprocess_denoise": "wand-sparkles",
    "preprocess_brightness": "sun-medium",
    "export_yolo": "package",
    "export_paddleocr": "file-output",
    "yolo_detect": "scan-search",
    "yolo_segment": "lasso",
    "yolo_classify": "tags",
    "yolo_pose": "user",
    "yolo_obb": "rotate-3d",
    "paddleocr_detect": "scan-text",
    "train_yolo": "rocket",
    "train_paddleocr": "rocket",
    "tool_base": "blocks",
    "yolo_engine": "cpu",
}


def resolve_icon_name(name: str) -> str:
    name = (name or "").strip()
    return _ALIASES.get(name, name)


def icon_path(name: str) -> Path:
    return ICON_DIR / f"{resolve_icon_name(name)}.svg"


def _render_svg(path: Path, color: str, size: int, scale: int = 2) -> QPixmap:
    if not path.is_file():
        return QPixmap()
    svg = path.read_text(encoding="utf-8")
    svg = svg.replace("currentColor", color)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    if not renderer.isValid():
        return QPixmap()
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, size * scale, size * scale))
    painter.end()
    pm.setDevicePixelRatio(scale)
    return pm


@lru_cache(maxsize=256)
def icon_pixmap(
    name: str,
    color: str = "#64748B",
    size: int = 16,
    scale: int = 2,
) -> QPixmap:
    return _render_svg(icon_path(name), color, size, scale)


@lru_cache(maxsize=512)
def icon(
    name: str,
    normal: str = "#64748B",
    active: str = "#0F172A",
    on: str = "#2563EB",
    disabled: str = "#CBD5E1",
    size: int = 16,
    style: str = "",
) -> QIcon:
    """按颜色/状态生成 QIcon；``style`` 仅为兼容旧 ``fa_icon`` 调用。"""
    res_name = resolve_icon_name(name)
    result = QIcon()
    for state, palette in (
        (QIcon.State.Off, (normal, active, on, disabled)),
        (QIcon.State.On, (on, on, on, disabled)),
    ):
        for mode, color in zip(
            (QIcon.Mode.Normal, QIcon.Mode.Active, QIcon.Mode.Selected, QIcon.Mode.Disabled),
            palette,
        ):
            pm = icon_pixmap(res_name, color, size)
            if not pm.isNull():
                result.addPixmap(pm, mode, state)
    return result


def fa_icon(
    name: str,
    normal: str = "#64748B",
    active: str = "#0F172A",
    on: str = "#2563EB",
    disabled: str = "#CBD5E1",
    size: int = 16,
    style: str = "",
) -> QIcon:
    """兼容旧接口的图标获取函数。"""
    return icon(
        name,
        normal=normal,
        active=active,
        on=on,
        disabled=disabled,
        size=size,
        style=style,
    )


@lru_cache(maxsize=8)
def logo_pixmap(size: int = 32, scale: int = 2) -> QPixmap:
    if not LOGO_PATH.is_file():
        return QPixmap()
    renderer = QSvgRenderer(str(LOGO_PATH))
    if not renderer.isValid():
        return QPixmap()
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, size * scale, size * scale))
    painter.end()
    pm.setDevicePixelRatio(scale)
    return pm


def logo_icon() -> QIcon:
    pm = logo_pixmap(32)
    return QIcon(pm) if not pm.isNull() else QIcon()


def tool_icon_name(tool_id: str = "", category: str = "", group: str = "") -> str:
    """工具的展示图标：优先按 tool_id，其次分类，最后分组。"""
    return (
        TOOL_ICONS.get(tool_id or "")
        or CATEGORY_ICONS.get(category or "")
        or GROUP_ICONS.get(group or "")
        or "box"
    )


def category_icon_name(category: str = "", group: str = "") -> str:
    return (
        CATEGORY_ICONS.get(category or "")
        or GROUP_ICONS.get(group or "")
        or "box"
    )


def group_icon_name(group: str = "") -> str:
    return GROUP_ICONS.get(group or "") or "layers"
