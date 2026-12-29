"""标注工具工作台基类（供各类画布标注/推理工具继承）。

参考工作台布局（三列）：
    ┌──────┬─────────────────────────────────┬────────────────┐
    │ 工具 │                                 │ 图片信息  折叠  ›│
    │ 竖排 │        中央画布区(子类放入内容)    ├────────────────┤
    │      │                                 │ ▸ 标签管理       │
    │ 缩小 │                                 │ ▸ <子类页2...>   │
    │ 100% │                                 │                │
    │ 放大 │                                 │                │
    ├──────┴─────────────────────────────────┤                │
    │  [▽筛选][＋] 缩略图(可折叠)                  [^]           │
    └────────────────────────────────────────┴────────────────┘

基类职责：
    - 左列：竖排绘图工具条（选中态高亮），底部为**缩放**按钮
      「缩小 / 100% / 放大」；
    - 中列：``content_host`` 画布（子类放入内容）+ 底部 ``SampleStrip``
      横向可折叠样本条 —— 左侧「标签筛选 / 添加图片」按钮 + 「^」折叠钮；
    - 右列：**QTabWidget** 参数面板 —— 首个 Tab 为共享的「标签管理」
      （支持新建 / 删除标签）；子类通过 :meth:`populate_param_panel`
      追加各自的功能页。

子类约定：
    - 重写 :meth:`tool_specs` / :attr:`default_active_tool` 控制工具条；
    - 在 ``__init__`` 中向 ``self.content_lay`` 添加中央内容，
      并调用 :meth:`set_canvas` 以便缩放联动；
    - 重写 :meth:`populate_param_panel`，以 ``self.tabs``（QTabWidget）
      为参数为“新增一个功能页”；
    - 重写 :meth:`refresh`（记得调用 ``super().refresh()``）。
"""
from __future__ import annotations

from functools import partial
from typing import Any, Dict, List

from PyQt6.QtCore import QEvent, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from frontend.ui.common.fa_icons import fa_icon
from frontend.ui.tools.sample_strip import SampleStrip
from frontend.ui.tools.view_common import label_color

_RAIL_STYLE = """
QFrame#toolbar { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 13px; }
QFrame#toolbar QPushButton { border: none; background: transparent; border-radius: 8px;
  min-height: 26px; min-width: 28px; max-width: 30px; padding: 0 2px; }
QFrame#toolbar QPushButton:hover { background: #F1F5F9; }
QFrame#toolbar QPushButton:checked { background: #EFF6FF; }
QFrame#toolbar QPushButton:disabled { background: transparent; }
QFrame#toolbar QPushButton#railtoggle { min-width: 24px; max-width: 24px; padding: 0 1px;
  border-radius: 7px; }
QFrame#toolbar QPushButton#railtoggle:hover { background: #F1F5F9; }
QFrame#toolbar QPushButton#zoom { min-height: 24px; min-width: 28px; max-width: 28px;
  padding: 0 2px; background: transparent; border: none; border-radius: 7px; }
QFrame#toolbar QPushButton#zoom:hover { background: #F1F5F9; }
QFrame#toolbar QLabel#zoomv { color: #64748B; font-size: 11px; font-weight: 600;
  padding: 0 4px; min-width: 38px; }
QFrame#toolbar QFrame#railsep { background: #E8EDF5; border: none; border-radius: 1px; }
"""

_PANEL_STYLE = """
QFrame#param { background: #FFFFFF; border-left: 1px solid #E6EAF2; }
QLabel#param_head { font-size: 14px; font-weight: 700; color: #0F172A; }
QLabel#param_sub { font-size: 11px; color: #64748B; }
QPushButton#collapse { border: none; background: transparent; min-width: 26px; max-width: 26px;
  min-height: 26px; max-height: 26px; border-radius: 7px; padding: 0; }
QPushButton#collapse:hover { background: #F1F5F9; }
QPushButton#primary { background: #2563EB; color: #FFFFFF; border: none;
  border-radius: 8px; padding: 5px 12px; font-size: 12px; font-weight: 600; }
QPushButton#primary:hover { background: #1D4ED8; }
QPushButton#primary:pressed { background: #1E40AF; }
QPushButton#primary:disabled { background: #BFDBFE; color: #FFFFFF; }
QPushButton#ghost { background: #FFFFFF; border: 1px solid #D5DDE9;
  border-radius: 8px; padding: 4px 10px; font-size: 12px; color: #334155; font-weight: 500; }
QPushButton#ghost:hover { background: #F8FAFC; border-color: #C3CEDF; color: #0F172A; }
QPushButton#ghost:disabled { color: #B6C2D2; background: #F8FAFC; border-color: #E9EEF5; }
QPushButton#danger { background: transparent; border: 1px solid #FECACA;
  border-radius: 7px; color: #DC2626; font-size: 11px; padding: 1px 6px; }
QPushButton#danger:hover { background: #FEF2F2; border-color: #FCA5A5; }
QPushButton#danger:disabled { color: #E2E8F0; border-color: #F1F5F9; }
QLineEdit { border: 1px solid #D5DDE9; border-radius: 8px; padding: 5px 9px;
  font-size: 12px; background: #FFFFFF; color: #0F172A; min-height: 18px; }
QLineEdit:focus { border-color: #60A5FA; }
QListWidget#labels { border: 1px solid #EEF2F7; border-radius: 10px;
  background: #FFFFFF; outline: none; padding: 3px; }
QListWidget#labels::item { border-bottom: 1px solid #F4F6FA; border-radius: 7px; }
QListWidget#labels::item:hover { background: #F8FAFC; border-bottom-color: transparent; }
QListWidget#labels::item:selected { background: #EFF6FF; border-bottom-color: transparent; }
"""


_TOOL_SPECS: List[Dict[str, Any]] = [
    {"id": "select", "icon": "hand-pointer", "style": "regular", "tip": "选择 / 编辑 (V)"},
    {"id": "rect", "icon": "square", "style": "regular", "tip": "矩形框标注 (R)"},
    {"id": "quad", "icon": "rectangle-list", "style": "regular", "tip": "四点文本框（OCR 标注）(Q)"},
    {"id": "obb", "icon": "object-ungroup", "style": "regular", "tip": "旋转框标注（OBB）(O)"},
    {"id": "keypoint", "icon": "circle-dot", "style": "regular", "tip": "关键点标注 (K)"},
    {"id": "cls", "icon": "list-alt", "style": "regular", "tip": "图像分类标注 (C)"},
    {"id": "polygon", "icon": "draw-polygon", "style": "solid", "tip": "多边形轮廓标注（实例分割）(P)"},
    {"id": "brush", "icon": "brush", "style": "", "icon_size": 20, "tip": "画笔：按住拖拽手绘区域 (B)"},
    {"id": "eraser", "icon": "eraser", "style": "", "icon_size": 20, "tip": "橡皮擦：点击删除选中标注 (E)"},
    {"id": "sam", "icon": "wand-sparkles", "style": "", "icon_size": 20, "tip": "智能分割（SAM 辅助：点/框提示生成多边形）(S)"},
]


class ToggleListWidget(QListWidget):
    """点击已选中项可取消选择的列表控件。"""

    def mousePressEvent(self, event) -> None:
        idx = self.indexAt(event.position().toPoint())
        item = self.item(idx.row()) if idx.isValid() else None
        if (
            event.button() == Qt.MouseButton.LeftButton
            and item is not None
            and self.currentRow() == idx.row()
            and item.isSelected()
        ):
            self.clearSelection()
            self.setCurrentRow(-1)
            event.accept()
            return
        super().mousePressEvent(event)


class AnnotationWorkbench(QWidget):
    """标注工具工作台（通用外壳）。"""

    sig_message = pyqtSignal(str, int)

    # 子类声明启用哪些公共工具；未声明的工具仍显示，但置灰禁用
    enabled_tool_ids: frozenset = frozenset({"select"})
    default_active_tool: str = "select"
    show_label_tab: bool = True

    def tool_specs(self) -> List[Dict[str, Any]]:
        enabled = set(self.enabled_tool_ids)
        return [
            {**spec, "enabled": spec["id"] in enabled} for spec in _TOOL_SPECS
        ]

    def __init__(self, ws, parent=None) -> None:
        super().__init__(parent)
        self.ws = ws
        self.session = ws.session
        self.active_tool: str = self.default_active_tool
        self.canvas = None  # 由子类通过 set_canvas 注入
        self._tool_btns: Dict[str, QPushButton] = {}
        self._build_ui()
        # 默认激活的工具（选中态）；内容刷新交由子类在构建后调用 refresh()
        self.set_active_tool(self.active_tool)

    # ------------------------------------------------------------------ #
    # 布局
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # 左侧视图列：画布内容 + 底部样本条；工具行作为悬浮栏覆盖在画布上方
        mid = QVBoxLayout()
        mid.setContentsMargins(0, 0, 0, 0)
        mid.setSpacing(0)

        self.content_host = QWidget()
        self.content_lay = QVBoxLayout(self.content_host)
        self.content_lay.setContentsMargins(12, 10, 12, 8)
        self.content_lay.setSpacing(8)
        mid.addWidget(self.content_host, 1)

        self.strip = SampleStrip(self.ws)
        self.strip.sample_activated.connect(self.ws.set_current_sample_index)
        mid.addWidget(self.strip)
        outer.addLayout(mid, 1)

        # 右侧停靠式标签/参数面板：占据布局右列，可整体收起/展开
        self._panel_card, self.tabs = self._build_panel()
        self.param_body = self.tabs  # 兼容子类 populate_param_panel(self.param_body)
        self._panel_collapsed = False
        outer.addWidget(self._panel_card)

        self._panel_expand = QPushButton(self)
        self._panel_expand.setFixedWidth(30)
        self._panel_expand.setIcon(
            fa_icon("panel-right-open", normal="#64748B", active="#2563EB", size=16)
        )
        self._panel_expand.setIconSize(QSize(16, 16))
        self._panel_expand.setCursor(Qt.CursorShape.PointingHandCursor)
        self._panel_expand.setToolTip("展开标签 / 参数面板")
        self._panel_expand.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding
        )
        self._panel_expand.setStyleSheet(
            "QPushButton { background: #FFFFFF; border: none;"
            " border-left: 1px solid #E6EAF2; padding: 0; border-radius: 0; }"
            "QPushButton:hover { background: #F1F5F9; }"
        )
        self._panel_expand.hide()
        self._panel_expand.clicked.connect(
            lambda: self.set_panel_collapsed(False)
        )
        outer.addWidget(self._panel_expand)

        outer.setStretch(0, 1)

        # 悬浮工具行（稍后在 set_canvas 时挂到画布上，背景透明）
        self.rail = self._build_rail(self.content_host)
        self.rail.hide()

    # ------------------------------------------------------------------ #
    # 顶部工具行（原左侧竖排工具条）
    # ------------------------------------------------------------------ #
    def _build_rail(self, parent: QWidget | None = None) -> QFrame:
        bar = QFrame(parent)
        bar.setObjectName("toolbar")
        bar.setFixedHeight(38)
        bar.setStyleSheet(_RAIL_STYLE)
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        shadow = QGraphicsDropShadowEffect(bar)
        shadow.setBlurRadius(18)
        shadow.setOffset(0, 3)
        shadow.setColor(QColor(15, 23, 42, 40))
        bar.setGraphicsEffect(shadow)
        h = QHBoxLayout(bar)
        h.setContentsMargins(6, 4, 8, 4)
        h.setSpacing(2)

        self._rail_collapsed = False
        self._rail_items: List[QWidget] = []
        self.btn_rail_toggle = QPushButton()
        self.btn_rail_toggle.setObjectName("railtoggle")
        self.btn_rail_toggle.setIcon(
            fa_icon("chevron-up", normal="#64748B", active="#0F172A", size=14)
        )
        self.btn_rail_toggle.setIconSize(QSize(14, 14))
        self.btn_rail_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rail_toggle.setToolTip("收起工具面板")
        self.btn_rail_toggle.clicked.connect(
            lambda: self.set_toolbar_collapsed(not self._rail_collapsed)
        )
        h.addWidget(self.btn_rail_toggle)

        for idx, spec in enumerate(self.tool_specs()):
            if idx in (1, 7):
                sep = QFrame()
                sep.setObjectName("railsep")
                sep.setFixedSize(1, 18)
                h.addSpacing(2)
                h.addWidget(sep)
                h.addSpacing(2)
                self._rail_items.append(sep)
            btn = QPushButton()
            btn.setObjectName("toolbtn")
            icon_size = int(spec.get("icon_size", 16))
            btn.setIcon(
                fa_icon(
                    spec["icon"],
                    normal="#64748B",
                    active="#0F172A",
                    on="#2563EB",
                    disabled="#CBD5E1",
                    size=icon_size,
                )
            )
            btn.setIconSize(QSize(icon_size, icon_size))
            btn.setToolTip(spec["tip"])
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if not spec.get("enabled", True):
                btn.setDisabled(True)
            btn.clicked.connect(
                lambda checked=False, sid=spec["id"]: self._on_tool(sid)
            )
            h.addWidget(btn)
            self._tool_btns[spec["id"]] = btn
            self._rail_items.append(btn)

        h.addStretch()

        sep2 = QFrame()
        sep2.setObjectName("railsep")
        sep2.setFixedSize(1, 18)
        h.addWidget(sep2)
        self._rail_items.append(sep2)
        h.addSpacing(4)

        # 缩放（缩小 / 100% / 放大 / 适应）
        self.zoom_label = QLabel("100%")
        self.zoom_label.setObjectName("zoomv")
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setToolTip("画布缩放比例（画布内滚轮亦可缩放）")
        h.addWidget(self.zoom_label)
        self._rail_items.append(self.zoom_label)

        self.btn_zoom_out = QPushButton()
        self.btn_zoom_out.setObjectName("zoom")
        self.btn_zoom_out.setIcon(
            fa_icon("zoom-out", normal="#64748B", active="#0F172A", size=15)
        )
        self.btn_zoom_out.setIconSize(QSize(15, 15))
        self.btn_zoom_out.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_zoom_out.setToolTip("缩小画布")
        self.btn_zoom_out.clicked.connect(self.zoom_out)
        h.addWidget(self.btn_zoom_out)
        self._rail_items.append(self.btn_zoom_out)

        self.btn_zoom_in = QPushButton()
        self.btn_zoom_in.setObjectName("zoom")
        self.btn_zoom_in.setIcon(
            fa_icon("zoom-in", normal="#64748B", active="#0F172A", size=15)
        )
        self.btn_zoom_in.setIconSize(QSize(15, 15))
        self.btn_zoom_in.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_zoom_in.setToolTip("放大画布")
        self.btn_zoom_in.clicked.connect(self.zoom_in)
        h.addWidget(self.btn_zoom_in)
        self._rail_items.append(self.btn_zoom_in)

        self.btn_zoom_fit = QPushButton()
        self.btn_zoom_fit.setObjectName("zoom")
        self.btn_zoom_fit.setIcon(
            fa_icon("maximize-2", normal="#64748B", active="#0F172A", size=15)
        )
        self.btn_zoom_fit.setIconSize(QSize(15, 15))
        self.btn_zoom_fit.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_zoom_fit.setToolTip("适应窗口（F）")
        self.btn_zoom_fit.clicked.connect(self.zoom_fit)
        h.addWidget(self.btn_zoom_fit)
        self._rail_items.append(self.btn_zoom_fit)

        return bar

    def set_toolbar_collapsed(self, collapsed: bool) -> None:
        """折叠/展开停靠在视图上方的工具面板。"""
        self._rail_collapsed = bool(collapsed)
        for widget in self._rail_items:
            widget.setVisible(not self._rail_collapsed)
        self.btn_rail_toggle.setIcon(
            fa_icon(
                "chevron-down" if self._rail_collapsed else "chevron-up",
                normal="#64748B",
                active="#0F172A",
                size=14,
            )
        )
        self.btn_rail_toggle.setToolTip(
            "展开工具面板" if self._rail_collapsed else "收起工具面板"
        )
        self.rail.setFixedHeight(26 if self._rail_collapsed else 38)
        self._position_floating_toolbar()

    def _on_tool(self, tool_id: str) -> None:
        self.set_active_tool(tool_id)

    def set_active_tool(self, tool_id: str) -> None:
        """切换当前工具（互斥选中态），并同步给画布。"""
        specs = {s["id"]: s for s in self.tool_specs()}
        spec = specs.get(tool_id)
        if spec is None or not spec.get("enabled", True):
            return
        self.active_tool = tool_id
        for tid, btn in self._tool_btns.items():
            btn.setChecked(tid == tool_id)
        if self.canvas is not None and hasattr(self.canvas, "set_tool"):
            self.canvas.set_tool(tool_id)
        if self.canvas is not None:
            self.on_tool_changed(tool_id)

    def on_tool_changed(self, tool_id: str) -> None:
        """工具切换后的钩子（子类可据此更新叠加层过滤等）。"""

    # ------------------------------------------------------------------ #
    # 最右参数面板（QTabWidget：首 Tab「标签管理」共享 + 子类追加页）
    # ------------------------------------------------------------------ #
    def _build_panel(self) -> tuple:
        card = QFrame()
        card.setObjectName("param")
        card.setFixedWidth(296)
        card.setStyleSheet(_PANEL_STYLE)
        cv = QVBoxLayout(card)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)

        # 头部：标题 + 折叠按钮
        head = QHBoxLayout()
        head.setContentsMargins(14, 12, 8, 10)
        head.setSpacing(7)
        head_icon = QLabel()
        head_icon.setPixmap(
            fa_icon("image", normal="#2563EB", size=15).pixmap(15, 15)
        )
        head.addWidget(head_icon)
        title = QLabel("图片信息")
        title.setObjectName("param_head")
        head.addWidget(title)
        head.addStretch()
        self.btn_collapse = QPushButton()
        self.btn_collapse.setObjectName("collapse")
        self.btn_collapse.setIcon(
            fa_icon("panel-right-close", normal="#64748B", active="#0F172A", size=16)
        )
        self.btn_collapse.setIconSize(QSize(16, 16))
        self.btn_collapse.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_collapse.setToolTip("收起标签 / 参数面板")
        head.addWidget(self.btn_collapse)
        cv.addLayout(head)

        # 可折叠主体：Tab 面板
        self._panel_body = QWidget()
        body = QVBoxLayout(self._panel_body)
        body.setContentsMargins(12, 4, 12, 12)
        body.setSpacing(8)

        # Tab 面板（现代分段胶囊风格）
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setStyleSheet(
            "QTabWidget::pane { border: none; border-radius: 10px;"
            " background: #FFFFFF; top: 6px; }"
            "QTabBar { background: #F3F6FB; border-radius: 9px; }"
            "QTabBar::tab { background: transparent; padding: 6px 12px;"
            " margin: 3px 2px; color: #64748B; font-size: 12px;"
            " border: none; border-radius: 7px; min-width: 44px; }"
            "QTabBar::tab:selected { color: #1D4ED8; font-weight: 600;"
            " background: #FFFFFF; }"
            "QTabBar::tab:hover:!selected { color: #0F172A; }"
        )
        body.addWidget(self.tabs, 1)

        cv.addWidget(self._panel_body, 1)
        self.btn_collapse.clicked.connect(self._toggle_panel)

        # 首个共享页：标签管理（预处理等非标注工具可关闭）
        if self.show_label_tab:
            self._build_label_tab()
        return card, self.tabs

    def _toggle_panel(self) -> None:
        self.set_panel_collapsed(not self._panel_collapsed)

    def set_panel_collapsed(self, collapsed: bool) -> None:
        """收起/展开右侧停靠面板；收起后布局右列保留窄条展开按钮。"""
        self._panel_collapsed = bool(collapsed)
        self._panel_card.setVisible(not self._panel_collapsed)
        self._panel_expand.setVisible(self._panel_collapsed)
        self._position_floating_toolbar()

    # ------------------------------------------------------------------ #
    # 「标签管理」Tab
    # ------------------------------------------------------------------ #
    def _build_label_tab(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(2, 10, 2, 2)
        lay.setSpacing(9)

        # 新建行
        add_row = QHBoxLayout()
        add_row.setSpacing(8)
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("新标签名（如 person）")
        self.label_edit.returnPressed.connect(self._on_new_label)
        add_row.addWidget(self.label_edit, 1)
        self.btn_label_add = QPushButton("新建")
        self.btn_label_add.setObjectName("primary")
        self.btn_label_add.setIcon(
            fa_icon(
                "plus",
                normal="#FFFFFF",
                active="#FFFFFF",
                on="#FFFFFF",
                disabled="#FFFFFF",
                size=13,
            )
        )
        self.btn_label_add.setIconSize(QSize(13, 13))
        self.btn_label_add.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_label_add.setToolTip("新建标签")
        self.btn_label_add.clicked.connect(self._on_new_label)
        add_row.addWidget(self.btn_label_add)
        lay.addLayout(add_row)

        # 已有标签列表（色点 + 名称 + 用量 + 删除）
        self.manage_list = QListWidget()
        self.manage_list.setObjectName("labels")
        self.manage_list.setToolTip("已有标签及标注用量；点击标签设为当前标注类别，点击 ✕ 删除标签")
        self.manage_list.itemClicked.connect(self._on_manage_label_clicked)
        lay.addWidget(self.manage_list, 1)

        self.tabs.addTab(page, "标签管理")

    def set_active_label(self, name: str) -> None:
        """将标签设为新标注的默认标签（支持选择标签的子类重写）。"""
        return None

    def active_label(self) -> str:
        """当前默认标注标签（用于标签管理列表的选中反馈）。"""
        return ""

    def _on_manage_label_clicked(self, item: QListWidgetItem) -> None:
        name = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
        if name:
            self._activate_label_from_manage(name)

    def _activate_label_from_manage(self, name: str) -> None:
        self.set_active_label(name)
        self._sync_manage_label_selection(name)

    def _sync_manage_label_selection(self, name: str) -> None:
        if not hasattr(self, "manage_list"):
            return
        self.manage_list.blockSignals(True)
        try:
            matched = None
            for i in range(self.manage_list.count()):
                item = self.manage_list.item(i)
                if str(item.data(Qt.ItemDataRole.UserRole) or "") == name:
                    matched = item
                    break
            if matched is not None:
                self.manage_list.setCurrentItem(matched)
                matched.setSelected(True)
            else:
                self.manage_list.clearSelection()
                self.manage_list.setCurrentRow(-1)
        finally:
            self.manage_list.blockSignals(False)

    def _on_new_label(self) -> None:
        name = self.label_edit.text().strip()
        if not name:
            self.ws.message("请输入标签名", 2000)
            return
        if not self.session.add_label(name):
            self.ws.message(f"标签「{name}」已存在", 2000)
            return
        self.label_edit.clear()
        self.session.collect_labels()
        self.ws.refresh_all()
        self.ws.message(f"已新建标签「{name}」", 2000)

    def _on_delete_label(self, name: str) -> None:
        usage = self._label_usage(name)
        if usage > 0:
            ret = QMessageBox.question(
                self,
                "删除标签",
                f"标签「{name}」当前被 {usage} 处标注使用。\n"
                "删除将同时移除这些标注，是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ret != QMessageBox.StandardButton.Yes:
                return
        removed = self.session.remove_label(name)
        self.ws.refresh_all()
        tail = f"，已移除 {removed} 处标注" if removed else ""
        self.ws.message(f"已删除标签「{name}」{tail}", 2500)

    def _label_usages(self) -> Dict[str, int]:
        return self.session.label_usages()

    def _label_usage(self, name: str) -> int:
        return self.session.label_usage(name)

    # ------------------------------------------------------------------ #
    # 撤销 / 重做
    # ------------------------------------------------------------------ #
    def _do_undo(self) -> None:
        label = self.session.undo()
        if label:
            self.ws.refresh_all()
            self.ws.message(f"已撤销：{label}", 1500)
        else:
            self.ws.message("没有可撤销的操作", 1500)

    def _do_redo(self) -> None:
        label = self.session.redo()
        if label:
            self.ws.refresh_all()
            self.ws.message(f"已重做：{label}", 1500)
        else:
            self.ws.message("没有可重做的操作", 1500)

    def refresh_label_list(self) -> None:
        """重建「标签管理」列表（会话标签 + 用量 + 删除按钮）。"""
        self.manage_list.blockSignals(True)
        try:
            self.manage_list.clear()
            labels = list(self.session.labels)
            if not labels:
                empty = QListWidgetItem("暂无标签，请在上方新建")
                empty.setForeground(QColor("#94A3B8"))
                empty.setSizeHint(QSize(0, 34))
                self.manage_list.addItem(empty)
                return
            usages = self._label_usages()
            for lb in labels:
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, lb)
                row = self._make_label_row(lb, usages.get(lb, 0))
                self.manage_list.addItem(item)
                self.manage_list.setItemWidget(item, row)
                item.setSizeHint(row.sizeHint())
        finally:
            self.manage_list.blockSignals(False)
        self._sync_manage_label_selection(self.active_label())

    def _make_label_row(self, name: str, usage: int) -> QWidget:
        color = label_color(name)
        container = QWidget()
        container.setStyleSheet("background: transparent;")
        container.setCursor(Qt.CursorShape.PointingHandCursor)
        container.setProperty("labelName", name)
        container.installEventFilter(self)
        h = QHBoxLayout(container)
        h.setContentsMargins(6, 5, 4, 5)
        h.setSpacing(8)

        dot = QLabel()
        dot.setFixedSize(10, 10)
        dot.setStyleSheet(
            f"background: {color.name()}; border-radius: 5px;"
        )
        dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        h.addWidget(dot)

        nm = QLabel(name)
        nm.setStyleSheet(
            "font-size: 12px; font-weight: 600; color: #1E293B;"
            " background: transparent;"
        )
        nm.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        h.addWidget(nm, 1)

        cnt = QLabel(f"{usage}")
        cnt.setStyleSheet(
            "font-size: 10px; font-weight: 600; color: #64748B;"
            " background: #F1F5F9; border-radius: 8px; padding: 1px 7px;"
        )
        cnt.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        cnt.setToolTip(f"共 {usage} 处标注")
        h.addWidget(cnt)

        del_btn = QPushButton()
        del_btn.setObjectName("danger")
        del_btn.setIcon(
            fa_icon("x", normal="#94A3B8", active="#DC2626", size=12)
        )
        del_btn.setIconSize(QSize(12, 12))
        del_btn.setFixedSize(22, 22)
        del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        del_btn.setToolTip(f"删除标签「{name}」")
        del_btn.clicked.connect(partial(self._on_delete_label, name))
        h.addWidget(del_btn)
        return container

    # ------------------------------------------------------------------ #
    # 子类扩展页：在 QTabWidget 中追加功能 Tab
    # ------------------------------------------------------------------ #
    def populate_param_panel(self, tabs: QTabWidget) -> None:
        """子类实现：向 ``tabs`` 追加自己的参数页。

        例如：
            page = QWidget()
            lay = QVBoxLayout(page); ...
            tabs.addTab(page, "标注")
        """
        page = QWidget()
        tip = QLabel("（由具体标注工具实现参数面板）")
        tip.setStyleSheet("font-size: 12px; color: #94A3B8;")
        v = QVBoxLayout(page)
        v.addWidget(tip)
        tabs.addTab(page, "参数")

    # ------------------------------------------------------------------ #
    # 缩放联动
    # ------------------------------------------------------------------ #
    def set_canvas(self, canvas) -> None:
        self.canvas = canvas
        if canvas is not None:
            # 悬浮工具行挂到画布之上，透明显示，随画布尺寸变化重新居中
            self.rail.setParent(canvas)
            canvas.installEventFilter(self)
            if hasattr(canvas, "sig_zoom_changed"):
                canvas.sig_zoom_changed.connect(self.set_zoom)
            if hasattr(canvas, "sig_undo"):
                canvas.sig_undo.connect(self._do_undo)
            if hasattr(canvas, "sig_redo"):
                canvas.sig_redo.connect(self._do_redo)
            if hasattr(canvas, "sig_update_annotation"):
                canvas.sig_update_annotation.connect(self._on_update_annotation)
            if hasattr(canvas, "sig_copy_annotation"):
                canvas.sig_copy_annotation.connect(self._on_copy_annotation)
            if hasattr(canvas, "sig_tool_hotkey"):
                canvas.sig_tool_hotkey.connect(self._on_tool)
            if hasattr(canvas, "sig_prev_sample"):
                canvas.sig_prev_sample.connect(lambda: self._nav_sample(-1))
            if hasattr(canvas, "sig_next_sample"):
                canvas.sig_next_sample.connect(lambda: self._nav_sample(1))
            if hasattr(canvas, "set_tool"):
                canvas.set_tool(self.active_tool)
            self.rail.show()
            self.rail.raise_()
            self._position_floating_toolbar()

    def _nav_sample(self, delta: int) -> None:
        step = getattr(self, "_step", None)
        if callable(step):
            step(delta)

    def _step(self, delta: int) -> None:
        """通用上/下一张导航（各工具页可复用）。"""
        if self.session.step(delta):
            self.ws.set_current_sample_index(self.session.current_index)

    def _on_update_annotation(self, annotation, coords) -> None:
        sample = self.session.current()
        if sample is None or not hasattr(self.session, "update_annotation"):
            return
        was_auto = getattr(annotation, "producer", "") != "manual"
        if self.session.update_annotation(sample, annotation, coords):
            self.ws.refresh_all()
            if was_auto and hasattr(self.ws, "message"):
                self.ws.message("已微调 AI 标注并转为人工标注", 1800)

    def _on_copy_annotation(self, annotation) -> None:
        sample = self.session.current()
        if sample is None or not hasattr(self.session, "duplicate_annotation"):
            return
        if self.session.duplicate_annotation(sample, annotation):
            self.ws.refresh_all()
            self.ws.message("已复制标注", 1500)

    def eventFilter(self, obj, event) -> bool:
        if obj is self.canvas and event.type() in (
            QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Move,
        ):
            self._position_floating_toolbar()
        label_name = obj.property("labelName")
        if (
            label_name
            and event.type() == QEvent.Type.MouseButtonRelease
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self._activate_label_from_manage(str(label_name))
            return True
        return super().eventFilter(obj, event)

    def _position_floating_toolbar(self) -> None:
        if self.canvas is None or self.rail is None:
            return
        hint = self.rail.sizeHint()
        width = max(hint.width(), self.rail.minimumSizeHint().width())
        x = max(8, (self.canvas.width() - width) // 2)
        height = 26 if self._rail_collapsed else 38
        self.rail.setGeometry(x, 12, width, height)
        self.rail.raise_()

    def set_zoom(self, scale: float) -> None:
        pct = int(round(scale * 100))
        self.zoom_label.setText(f"{pct}%")
        self.zoom_label.setToolTip(f"画布缩放比例 {pct}%（画布内滚轮亦可缩放）")

    def zoom_in(self) -> None:
        if self.canvas is not None and hasattr(self.canvas, "zoom_in"):
            self.canvas.zoom_in()

    def zoom_out(self) -> None:
        if self.canvas is not None and hasattr(self.canvas, "zoom_out"):
            self.canvas.zoom_out()

    def zoom_fit(self) -> None:
        if self.canvas is not None and hasattr(self.canvas, "fit_image"):
            self.canvas.fit_image()

    # ------------------------------------------------------------------ #
    # 刷新
    # ------------------------------------------------------------------ #
    def refresh(self) -> None:
        """刷新底部样本条 / 标签管理（子类在 super() 后刷自己）。"""
        self.strip.refresh()
        if self.show_label_tab:
            self.refresh_label_list()