"""流程依赖面板。

右侧工作区面板：初始为空，用户在流程中添加工具（流程旁「＋ 添加工具」
按钮 / 工具节点右键「选择添加工具…」/ 点击流程中的工具节点）后，
展示该工具的**流程依赖**：

    - 上游依赖链：按 alg.tools_registry 中 dependencies 字段递归解析，
      以「工具基类 → 引擎 → 本工具」步骤条形式展示
    - 下游工具：依赖本工具的其他工具
    - 所属分组 / 分类等基本信息

切换工具时整块替换内容容器，避免控件残留。

ToolBaseWindow 保留为独立的 QDialog 包装，便于独立调试与复用。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from frontend.tools_registry import TOOL_REGISTRY, get_tool
from frontend.ui.common.fa_icons import icon_pixmap, tool_icon_name
from frontend.ui.theme import tool_color

# 分组 → 主题色（与流程图一致）
_GROUP_COLORS: Dict[str, str] = {
    "通用工具": "#0EA5E9",
    "YOLO工具": "#F59E0B",
    "Paddle工具": "#10B981",
    "系统": "#64748B",
}

# 基础信息区样式
_TITLE_STYLE = "font-size: 20px; font-weight: 700; color: #0F172A;"
_META_STYLE = "font-size: 12px; color: #64748B;"
_DESC_STYLE = "font-size: 13px; color: #475569;"


def _resolve_chain(tool_id: str) -> List[Dict[str, Any]]:
    """递归解析 dependencies，得到从工具基类到本工具的有序链。"""
    chain: List[Dict[str, Any]] = []
    seen: set = set()

    def walk(tid: str) -> None:
        if tid in seen:
            return
        seen.add(tid)
        meta = get_tool(tid)
        for dep in meta.get("dependencies", []):
            walk(dep)
        chain.append(meta)

    walk(tool_id)
    return chain


def _downstream_tools(tool_id: str) -> List[Dict[str, Any]]:
    """返回注册表中直接依赖该工具的其他工具。"""
    return [t for t in TOOL_REGISTRY.values()
            if tool_id in t.get("dependencies", [])]


class ToolBasePanel(QWidget):
    """流程依赖面板：初始为空，添加工具后展示该工具的流程依赖。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tool: Optional[Dict[str, Any]] = None
        self._content: Optional[QWidget] = None

        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(0, 0, 0, 0)
        self._show_empty()

    # ------------------------------------------------------------------ #
    # 内容切换：整块替换容器，避免控件残留
    # ------------------------------------------------------------------ #
    def _replace_content(self, new_content: QWidget) -> None:
        """用新内容容器整体替换旧容器。

        旧容器通过 setParent(None) 立即脱离对象树（findChildren 不再可见、
        不再受父面板布局影响），随后 deleteLater 释放内存。
        """
        if self._content is not None:
            old = self._content
            self._root.removeWidget(old)
            old.hide()
            old.setParent(None)
            old.deleteLater()
        self._content = new_content
        self._root.addWidget(new_content)

    def _show_empty(self) -> None:
        """初始空状态：纯空白，不显示任何内容。"""
        self._tool = None
        self._replace_content(QWidget())

    # ------------------------------------------------------------------ #
    # 流程依赖展示
    # ------------------------------------------------------------------ #
    def show_dependency(self, tool_id: str) -> None:
        """展示指定工具的流程依赖。"""
        self._tool = get_tool(tool_id)
        self._replace_content(self._build_content())

    def _build_content(self) -> QWidget:
        assert self._tool is not None

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(14)

        tool_id = self._tool["id"]
        group = self._tool["group"]
        category = self._tool.get("category", "")
        color = tool_color(tool_id, category, self._tool.get("kind", ""), group)

        # ---------- 标题区 ----------
        title_row = QHBoxLayout()
        title_row.setSpacing(12)
        icon_chip = QLabel()
        icon_chip.setFixedSize(46, 46)
        icon_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_chip.setPixmap(icon_pixmap(
            tool_icon_name(tool_id, category, group), color=color, size=24
        ))
        icon_chip.setStyleSheet(
            f"background: {self._rgba(color, 0.12)};"
            f" border: 1px solid {self._rgba(color, 0.26)}; border-radius: 12px;"
        )
        title_row.addWidget(icon_chip)

        title_box = QVBoxLayout()
        title_box.setSpacing(3)
        title = QLabel(self._tool["name"])
        title.setStyleSheet(_TITLE_STYLE)
        meta = QLabel(f"{group} · {category}")
        meta.setStyleSheet(_META_STYLE)
        title_box.addWidget(title)
        title_box.addWidget(meta)
        title_row.addLayout(title_box, 1)
        layout.addLayout(title_row)

        # ---------- 描述 ----------
        desc = QLabel(self._tool["description"])
        desc.setWordWrap(True)
        desc.setStyleSheet(
            "font-size: 13px; color: #475569; background: #F8FAFC;"
            " border: 1px solid #E6EAF2; border-radius: 12px; padding: 12px;"
        )
        layout.addWidget(desc)

        # ---------- 流程依赖：上游链路 ----------
        chain = _resolve_chain(tool_id)
        dep_card, dep_layout = self._make_section("流程依赖", "git-branch")

        tip = QLabel("上游依赖链路（按顺序运行）")
        tip.setStyleSheet("font-size: 12px; color: #94A3B8;")
        dep_layout.addWidget(tip)

        steps_row = QHBoxLayout()
        steps_row.setSpacing(6)
        for i, meta in enumerate(chain):
            is_current = i == len(chain) - 1
            steps_row.addWidget(self._make_step(meta["name"], color, is_current))
            if not is_current:
                arrow = QLabel()
                arrow.setPixmap(icon_pixmap("chevron-right", color="#94A3B8", size=16))
                arrow.setAlignment(Qt.AlignmentFlag.AlignVCenter)
                steps_row.addWidget(arrow)
        steps_row.addStretch()
        dep_layout.addLayout(steps_row)
        layout.addWidget(dep_card)

        # ---------- 下游工具 ----------
        downstream = _downstream_tools(tool_id)
        down_card, down_layout = self._make_section("下游工具", "workflow")

        if downstream:
            tip = QLabel("以下工具运行时依赖本工具：")
            tip.setStyleSheet("font-size: 12px; color: #94A3B8;")
            down_layout.addWidget(tip)
            chips_row = QHBoxLayout()
            chips_row.setSpacing(8)
            for t in downstream:
                chips_row.addWidget(self._make_chip(t["name"], color))
            chips_row.addStretch()
            down_layout.addLayout(chips_row)
        else:
            none_label = QLabel("暂无工具依赖本工具。")
            none_label.setStyleSheet("font-size: 12px; color: #94A3B8;")
            down_layout.addWidget(none_label)
        layout.addWidget(down_card)

        # ---------- 位置信息 ----------
        pos_row = QHBoxLayout()
        pos_row.setSpacing(6)
        pos_icon = QLabel()
        pos_icon.setPixmap(icon_pixmap("layers", color="#94A3B8", size=14))
        pos_row.addWidget(pos_icon)
        pos_label = QLabel(f"所属分组：{group}    分类：{category}")
        pos_label.setStyleSheet(_META_STYLE)
        pos_row.addWidget(pos_label)
        pos_row.addStretch()
        layout.addLayout(pos_row)

        layout.addStretch()
        return content

    # ------------------------------------------------------------------ #
    # 依赖展示控件
    # ------------------------------------------------------------------ #
    @staticmethod
    def _rgba(hex_color: str, alpha: float) -> str:
        from PyQt6.QtGui import QColor

        c = QColor(hex_color)
        return f"rgba({c.red()}, {c.green()}, {c.blue()}, {alpha:.2f})"

    def _make_section(self, title: str, icon_name: str):
        card = QFrame()
        card.setObjectName("depCard")
        card.setStyleSheet(
            "QFrame#depCard { background: #FFFFFF; border: 1px solid #E6EAF2;"
            " border-radius: 12px; }"
        )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(10)
        head = QHBoxLayout()
        head.setSpacing(6)
        ic = QLabel()
        ic.setPixmap(icon_pixmap(icon_name, color="#64748B", size=14))
        head.addWidget(ic)
        lbl = QLabel(title)
        lbl.setStyleSheet("font-size: 12px; font-weight: 700; color: #334155;")
        head.addWidget(lbl)
        head.addStretch()
        lay.addLayout(head)
        return card, lay

    def _make_step(self, name: str, color: str, highlight: bool) -> QWidget:
        """上游链路中的一个步骤：高亮当前工具，其余为柔和胶囊。"""
        step = QWidget()
        row = QHBoxLayout(step)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        label = QLabel(name)
        if highlight:
            label.setStyleSheet(
                "font-size: 13px; font-weight: 700; color: #0F172A;"
                f" background: {self._rgba(color, 0.10)};"
                f" border: 1px solid {self._rgba(color, 0.55)}; border-radius: 14px;"
                " padding: 5px 14px;"
            )
        else:
            label.setStyleSheet(
                "font-size: 12px; color: #475569;"
                " background: #F1F5F9; border: 1px solid #E6EAF2;"
                " border-radius: 14px; padding: 5px 12px;"
            )
        row.addWidget(label)
        return step

    def _make_chip(self, name: str, color: str) -> QWidget:
        """下游工具 chip 标签。"""
        chip = QLabel(name)
        chip.setStyleSheet(
            f"color: {color}; background: {self._rgba(color, 0.08)};"
            f" border: 1px solid {self._rgba(color, 0.25)}; border-radius: 12px;"
            " padding: 4px 12px; font-size: 12px; font-weight: 600;"
        )
        return chip


class ToolBaseWindow(QDialog):
    """流程依赖独立窗口（包装 ToolBasePanel，供独立调试/复用）。"""

    def __init__(self, tool_id: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        panel = ToolBasePanel(self)
        panel.show_dependency(tool_id)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel)
        self.setWindowTitle(f"{get_tool(tool_id)['name']} - 流程依赖")
        self.setMinimumSize(560, 520)