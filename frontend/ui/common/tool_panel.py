"""工具选择面板。

现代工具选择弹窗：搜索框 + 可折叠多级工具树（工具组 → 分类 → 工具项），
分组/分类/工具均使用本地 Lucide 图标与主题色，单击工具项发射
``tool_clicked(tool_id)``。
"""
from __future__ import annotations

from typing import Dict, List

from PyQt6.QtCore import QSettings, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from frontend import tools_registry
from frontend.ui.common.fa_icons import (
    category_icon_name,
    fa_icon,
    group_icon_name,
    tool_icon_name,
)
from frontend.ui.theme import (
    CATEGORY_COLORS,
    GROUP_COLORS,
    PRIMARY,
    TEXT,
    TEXT_MUTED,
    tool_color,
)

_TREE_STYLE = """
QTreeWidget {
    background: transparent;
    border: none;
    outline: none;
    font-size: 12px;
}
QTreeWidget::item {
    padding: 5px 4px;
    border-radius: 7px;
    margin: 1px 0;
}
QTreeWidget::item:hover { background: #F1F5F9; }
QTreeWidget::item:selected {
    background: #EFF6FF;
    color: #1D4ED8;
}
"""

_RECENT_BTN_STYLE = """
QPushButton {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 7px;
    padding: 4px 8px; font-size: 11px; color: #334155; text-align: left;
}
QPushButton:hover { background: #EFF6FF; border-color: #BFDBFE; color: #1D4ED8; }
"""

_RECENT_MAX = 6
_RECENT_SETTINGS_KEY = "ui/recent_tools"
_RECENT_TOOLS: List[str] | None = None


def _recent_settings() -> QSettings:
    return QSettings("AiLabeling", "AiLabeling")


def get_recent_tools() -> List[str]:
    """读取最近使用的工具 id（过滤已移除/系统工具，保持去重顺序）。"""
    global _RECENT_TOOLS
    if _RECENT_TOOLS is None:
        try:
            raw = _recent_settings().value(_RECENT_SETTINGS_KEY, [])
        except Exception:  # noqa: BLE001
            raw = []
        if isinstance(raw, str):
            raw = [raw]
        loaded: List[str] = []
        if isinstance(raw, (list, tuple)):
            for item in raw:
                tid = str(item or "").strip()
                if not tid or tid in loaded:
                    continue
                meta = tools_registry.TOOL_REGISTRY.get(tid)
                if meta is None or tools_registry.is_system_tool(meta):
                    continue
                loaded.append(tid)
        _RECENT_TOOLS = loaded[:_RECENT_MAX]
    return list(_RECENT_TOOLS)


def record_recent_tool(tool_id: str) -> None:
    """记录一次工具选择（置顶、去重、最多保留 6 个，并持久化）。"""
    global _RECENT_TOOLS
    tid = str(tool_id or "").strip()
    if not tid:
        return
    meta = tools_registry.TOOL_REGISTRY.get(tid)
    if meta is None or tools_registry.is_system_tool(meta):
        return
    current = [t for t in get_recent_tools() if t != tid]
    current.insert(0, tid)
    _RECENT_TOOLS = current[:_RECENT_MAX]
    try:
        _recent_settings().setValue(_RECENT_SETTINGS_KEY, _RECENT_TOOLS)
    except Exception:  # noqa: BLE001
        pass


def reset_recent_tools() -> None:
    global _RECENT_TOOLS
    _RECENT_TOOLS = []
    try:
        _recent_settings().remove(_RECENT_SETTINGS_KEY)
    except Exception:  # noqa: BLE001
        pass


class ToolTreeWidget(QWidget):
    """可复用的工具分类树。"""

    tool_clicked = pyqtSignal(str)

    def __init__(
        self, parent: QWidget | None = None, include_system: bool = False
    ) -> None:
        super().__init__(parent)
        self.include_system = bool(include_system)
        self._tree: QTreeWidget | None = None
        self._build()

    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._tree = QTreeWidget()
        self._tree.setObjectName("toolTree")
        self._tree.setHeaderHidden(True)
        self._tree.setRootIsDecorated(True)
        self._tree.setIndentation(16)
        self._tree.setAnimated(True)
        self._tree.setStyleSheet(_TREE_STYLE)
        self._tree.itemClicked.connect(self._on_item_clicked)
        root.addWidget(self._tree)
        self._populate()

    def rebuild(self) -> None:
        """注册表更新后重建工具树。"""
        if self._tree is None:
            return
        self._tree.clear()
        self._populate()

    def _populate(self) -> None:
        for g in tools_registry.TOOL_GROUPS:
            group_name = str(g.get("name") or "")
            if (
                group_name == tools_registry.SYSTEM_GROUP_NAME
                and not self.include_system
            ):
                continue
            self._build_group(group_name)

    @staticmethod
    def _icon(name: str, color: str):
        return fa_icon(
            name,
            normal=color,
            active=color,
            on=color,
            disabled="#94A3B8",
            size=15,
        )

    def _build_group(self, group_name: str) -> None:
        """构建某个工具组下的整棵子树：分组节点 → 分类节点 → 工具项。

        系统基座工具（group=系统 / kind=system）默认隐藏；仅在
        include_system=True 时显示并置灰（不可点击）。
        """
        if group_name == tools_registry.SYSTEM_GROUP_NAME and not self.include_system:
            return
        gcolor = GROUP_COLORS.get(group_name, "#0EA5E9")
        tools: List[tuple] = []
        for t in tools_registry.get_tools_by_group(group_name):
            sys_tool = tools_registry.is_system_tool(t)
            if sys_tool and not self.include_system:
                continue
            tools.append((t, sys_tool))
        if not tools:
            return
        gitem = QTreeWidgetItem(self._tree)
        gitem.setText(0, group_name)
        gitem.setIcon(0, self._icon(group_icon_name(group_name), gcolor))
        gitem.setToolTip(0, "工具分组")
        gitem.setFlags(gitem.flags() & ~Qt.ItemFlag.ItemIsSelectable)
        gitem.setSizeHint(0, QSize(0, 30))
        font = QFont("Microsoft YaHei", 9)
        font.setBold(True)
        gitem.setFont(0, font)
        gitem.setForeground(0, QColor(TEXT))

        categories: Dict[str, List[tuple]] = {}
        for pair in tools:
            t = pair[0]
            categories.setdefault(t.get("category", "其他"), []).append(pair)

        for cat, pairs in categories.items():
            ccolor = CATEGORY_COLORS.get(cat, gcolor)
            citem = QTreeWidgetItem(gitem)
            citem.setText(0, f"{cat}  ({len(pairs)})")
            citem.setIcon(0, self._icon(category_icon_name(cat, group_name), ccolor))
            citem.setToolTip(0, cat)
            citem.setFlags(citem.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            citem.setSizeHint(0, QSize(0, 28))
            cat_font = QFont("Microsoft YaHei", 8)
            cat_font.setBold(True)
            citem.setFont(0, cat_font)
            citem.setForeground(0, QColor("#64748B"))

            for t, sys_tool in pairs:
                child = QTreeWidgetItem(citem)
                child.setText(0, t["name"])
                tcolor = tool_color(
                    t.get("id", ""),
                    t.get("category", ""),
                    t.get("kind", ""),
                    t.get("group", ""),
                )
                child.setIcon(
                    0,
                    self._icon(
                        tool_icon_name(
                            t.get("id", ""),
                            t.get("category", ""),
                            t.get("group", ""),
                        ),
                        "#94A3B8" if sys_tool else tcolor,
                    ),
                )
                tip = str(t.get("description", "") or "")
                if sys_tool:
                    tip = "系统基座工具（仅内部依赖，不直接添加到流程）" + (
                        f"\n{tip}" if tip else ""
                    )
                    child.setFlags(
                        child.flags()
                        & ~Qt.ItemFlag.ItemIsEnabled
                        & ~Qt.ItemFlag.ItemIsSelectable
                    )
                    child.setForeground(0, QColor("#94A3B8"))
                else:
                    child.setForeground(0, QColor("#334155"))
                child.setToolTip(0, tip)
                child.setData(0, Qt.ItemDataRole.UserRole, t["id"])
                child.setSizeHint(0, QSize(0, 30))
                citem.addChild(child)

            citem.setExpanded(True)

        gitem.setExpanded(True)

    # ------------------------------------------------------------------ #
    def select_group(self, group_name: str) -> None:
        """程序化展开并定位某个工具组。"""
        if not group_name or self._tree is None:
            return
        for i in range(self._tree.topLevelItemCount()):
            gitem = self._tree.topLevelItem(i)
            if group_name in gitem.text(0):
                self._tree.expandItem(gitem)
                for j in range(gitem.childCount()):
                    self._tree.expandItem(gitem.child(j))
                self._tree.scrollToItem(gitem)
                return

    def apply_filter(self, keyword: str) -> None:
        """按关键字过滤工具项 / 分类 / 分组。"""
        if self._tree is None:
            return
        kw = (keyword or "").strip().lower()

        def filter_children(parent: QTreeWidgetItem) -> bool:
            has_visible = False
            if parent.data(0, Qt.ItemDataRole.UserRole):
                visible = (not kw) or kw in parent.text(0).lower() or kw in str(
                    parent.toolTip(0) or ""
                ).lower()
                parent.setHidden(not visible)
                return visible
            for idx in range(parent.childCount()):
                child = parent.child(idx)
                if filter_children(child):
                    has_visible = True
            parent.setHidden(not has_visible)
            if has_visible:
                parent.setExpanded(True)
            return has_visible

        for i in range(self._tree.topLevelItemCount()):
            filter_children(self._tree.topLevelItem(i))

    def _on_item_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        tool_id = item.data(0, Qt.ItemDataRole.UserRole)
        if tool_id:
            self.tool_clicked.emit(tool_id)


class ToolPanel(QWidget):
    """带标题栏与搜索的工具选择弹窗。"""

    tool_clicked = pyqtSignal(str)  # tool_id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("toolPanel")
        self.setFixedSize(380, 500)
        self.setStyleSheet(
            "QWidget#toolPanel { background: #FFFFFF; border: 1px solid #E2E8F0;"
            " border-radius: 14px; }"
        )
        self._recent_buttons: Dict[str, QPushButton] = {}
        self._build_ui()
        self._refresh_recent()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(8)
        title = QLabel("选择要添加的工具")
        title.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {TEXT};")
        head.addWidget(title)
        head.addStretch()
        tip = QLabel("单击添加")
        tip.setStyleSheet(f"font-size: 11px; color: {TEXT_MUTED};")
        head.addWidget(tip)
        root.addLayout(head)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索工具名称或分类…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.addAction(
            fa_icon("search", normal="#94A3B8", active=PRIMARY, size=15),
            QLineEdit.ActionPosition.LeadingPosition,
        )
        self.search_edit.textChanged.connect(self._on_search_changed)
        root.addWidget(self.search_edit)

        # 最近使用区域（默认无记录时隐藏；搜索时隐藏）
        self._recent_host = QWidget()
        recent_lay = QVBoxLayout(self._recent_host)
        recent_lay.setContentsMargins(0, 0, 0, 0)
        recent_lay.setSpacing(4)
        recent_title = QLabel("最近使用")
        recent_title.setStyleSheet(f"font-size: 11px; font-weight: 700; color: {TEXT_MUTED};")
        recent_lay.addWidget(recent_title)
        self._recent_grid = QGridLayout()
        self._recent_grid.setContentsMargins(0, 0, 0, 0)
        self._recent_grid.setHorizontalSpacing(6)
        self._recent_grid.setVerticalSpacing(4)
        recent_lay.addLayout(self._recent_grid)
        root.addWidget(self._recent_host)

        self._tree = ToolTreeWidget()
        self._tree.tool_clicked.connect(self._on_tool_selected)
        root.addWidget(self._tree, 1)

    def _refresh_recent(self) -> None:
        while self._recent_grid.count():
            item = self._recent_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._recent_buttons = {}
        recent = get_recent_tools()
        for idx, tid in enumerate(recent):
            meta = tools_registry.TOOL_REGISTRY.get(tid)
            if not meta or tools_registry.is_system_tool(meta):
                continue
            btn = QPushButton(str(meta.get("name") or tid))
            btn.setStyleSheet(_RECENT_BTN_STYLE)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"最近使用：{meta.get('name', tid)}")
            btn.clicked.connect(
                lambda _checked=False, tool_id=tid: self._on_recent_clicked(tool_id)
            )
            self._recent_grid.addWidget(btn, idx // 3, idx % 3)
            self._recent_buttons[tid] = btn
        visible = bool(self._recent_buttons) and not self.search_edit.text().strip()
        self._recent_host.setVisible(visible)

    def _on_tool_selected(self, tool_id: str) -> None:
        record_recent_tool(tool_id)
        self._refresh_recent()
        self.tool_clicked.emit(tool_id)

    def _on_recent_clicked(self, tool_id: str) -> None:
        record_recent_tool(tool_id)
        self._refresh_recent()
        self.tool_clicked.emit(tool_id)

    def _on_search_changed(self, text: str) -> None:
        self._tree.apply_filter(text)
        if hasattr(self, "_recent_host"):
            self._recent_host.setVisible(
                not text.strip() and bool(self._recent_buttons)
            )

    def select_group(self, group_name: str) -> None:
        """程序化选中某个工具组。"""
        self._tree.select_group(group_name)
