"""Font Awesome 7 图标加载助手（直接渲染本地 SVG，支持配色与选中态）。"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from PyQt6.QtCore import QByteArray, QRectF, Qt
from PyQt6.QtGui import QIcon, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer

FA_ROOT = Path(os.environ.get("FA_ROOT", r"D:\Code\Font-Awesome-7.x"))
_SVG_DIR = FA_ROOT / "svgs"


def _render(name: str, color: str, size: int, style: str, scale: int = 2) -> QPixmap:
    path = (_SVG_DIR / f"{name}.svg") if not style else (_SVG_DIR / style / f"{name}.svg")
    if not path.is_file():
        return QPixmap()
    svg = path.read_text(encoding="utf-8")
    svg = svg.replace("currentColor", color)
    svg = svg.replace('stroke="black"', f'stroke="{color}"')
    svg = svg.replace('fill="black"', f'fill="{color}"')
    svg = svg.replace('fill="white"', 'fill="none"')
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    if not renderer.isValid():
        return QPixmap()
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    renderer.render(painter, QRectF(0, 0, size * scale, size * scale))
    painter.end()
    pm.setDevicePixelRatio(scale)
    return pm


@lru_cache(maxsize=128)
def fa_icon(
    name: str,
    normal: str = "#475569",
    active: str = "#0F172A",
    on: str = "#0F766E",
    disabled: str = "#CBD5E1",
    size: int = 16,
    style: str = "solid",
) -> QIcon:
    icon = QIcon()
    for state, colors in (
        (QIcon.State.Off, (normal, active, on, disabled)),
        (QIcon.State.On, (on, on, on, disabled)),
    ):
        off, active_c, on_c, disabled_c = colors
        for mode, color in (
            (QIcon.Mode.Normal, off),
            (QIcon.Mode.Active, active_c),
            (QIcon.Mode.Selected, on_c),
            (QIcon.Mode.Disabled, disabled_c),
        ):
            pm = _render(name, color, size, style)
            if not pm.isNull():
                icon.addPixmap(pm, mode, state)
    return icon
