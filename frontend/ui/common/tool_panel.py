"""工具选择面板。

现代工具选择弹窗：搜索框 + 可折叠多级工具树（工具组 → 分类 → 工具项），
分组/分类/工具均使用本地 Lucide 图标与主题色，单击工具项发射
``tool_clicked(tool_id)``。
"""
from __future__ import annotations

from typing import Dict, List

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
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


class ToolTreeWidget(QWidget):
    """可复用的工具分类树。"""

    tool_clicked = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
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

        for g in tools_registry.TOOL_GROUPS:
            self._build_group(g["name"])
        root.addWidget(self._tree)

    def rebuild(self) -> None:
        """注册表更新后重建工具树。"""
        self._tree.clear()
        for g in tools_registry.TOOL_GROUPS:
            self._build_group(g["name"])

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
        """构建某个工具组下的整棵子树：分组节点 → 分类节点 → 工具项。"""
        gcolor = GROUP_COLORS.get(group_name, "#0EA5E9")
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

        tools = tools_registry.get_tools_by_group(group_name)
        categories: Dict[str, List[dict]] = {}
        for t in tools:
            categories.setdefault(t.get("category", "其他"), []).append(t)

        for cat, items in categories.items():
            ccolor = CATEGORY_COLORS.get(cat, gcolor)
            citem = QTreeWidgetItem(gitem)
            citem.setText(0, f"{cat}  ({len(items)})")
            citem.setIcon(0, self._icon(category_icon_name(cat, group_name), ccolor))
            citem.setToolTip(0, cat)
            citem.setFlags(citem.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            citem.setSizeHint(0, QSize(0, 28))
            cat_font = QFont("Microsoft YaHei", 8)
            cat_font.setBold(True)
            citem.setFont(0, cat_font)
            citem.setForeground(0, QColor("#64748B"))

            for t in items:
                child = QTreeWidgetItem(citem)
                child.setText(0, t["name"])
                child.setIcon(
                    0,
                    self._icon(
                        tool_icon_name(
                            t.get("id", ""),
                            t.get("category", ""),
                            t.get("group", ""),
                        ),
                        tool_color(
                            t.get("id", ""),
                            t.get("category", ""),
                            t.get("kind", ""),
                            t.get("group", ""),
                        ),
                    ),
                )
                child.setToolTip(0, t.get("description", ""))
                child.setData(0, Qt.ItemDataRole.UserRole, t["id"])
                child.setForeground(0, QColor("#334155"))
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
        self.setFixedSize(380, 480)
        self.setStyleSheet(
            "QWidget#toolPanel { background: #FFFFFF; border: 1px solid #E2E8F0;"
            " border-radius: 14px; }"
        )
        self._build_ui()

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

        self._tree = ToolTreeWidget()
        self._tree.tool_clicked.connect(self.tool_clicked.emit)
        root.addWidget(self._tree, 1)

    def _on_search_changed(self, text: str) -> None:
        self._tree.apply_filter(text)

    def select_group(self, group_name: str) -> None:
        """程序化选中某个工具组。"""
        self._tree.select_group(group_name)
