"""AI 标注训练软件主窗口 —— 前端 PyQt6 桌面客户端。

通过 HTTP API 与后端 FastAPI 服务通信。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QAction, QCursor, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from frontend.core.sync import SyncQueue
from frontend.project_manager import ProjectManager, is_valid_name
from frontend.tools_registry import get_tool, init_from_api
from frontend.ui.common.fa_icons import fa_icon, logo_icon
from frontend.ui.common.tool_flow_view import ToolFlowView
from frontend.ui.common.tool_panel import ToolPanel
from frontend.ui.main.startup_page import NewProjectDialog, StartupPage
from frontend.ui.parts.flow_workspace import FlowWorkspace
from frontend.ui.theme import TEXT_MUTED, apply_theme


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        init_from_api()
        self._pm = ProjectManager()
        self._projects: list = []
        self._current_project: Optional[dict] = None

        self.setWindowTitle("AI 标注训练软件")
        self.resize(1280, 800)
        self.setMinimumSize(1000, 660)
        apply_theme(QApplication.instance())
        app_icon = logo_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)

        self._tool_picker_panel: QWidget | None = None
        self._initial_ratio_applied = False
        self._loading_project = False

        # 自动同步队列：流程参数改动防抖提交后端
        self._sync = SyncQueue(self)
        self._sync.register("pipeline", self._save_pipeline)
        self._sync.sig_error.connect(
            lambda msg: self.statusBar().showMessage(msg, 4000)
        )

        self._build_central()
        self._build_dock()
        self._build_menu()

        self.save_status_label = QLabel("")
        self.save_status_label.setStyleSheet(
            "color: #64748B; font-size: 12px; padding-right: 10px;"
        )
        self.statusBar().addPermanentWidget(self.save_status_label)
        self._workspace.sig_save_status.connect(self._on_save_status)

        self._init_project()

        self.statusBar().showMessage("就绪")
        self._update_title()

    def _on_save_status(self, text: str) -> None:
        self.save_status_label.setText(text or "")
        if "失败" in (text or ""):
            self.save_status_label.setStyleSheet(
                "color: #DC2626; font-size: 12px; font-weight: 600;"
                " padding-right: 10px;"
            )
        elif "已保存" in (text or ""):
            self.save_status_label.setStyleSheet(
                "color: #059669; font-size: 12px; padding-right: 10px;"
            )
        else:
            self.save_status_label.setStyleSheet(
                "color: #64748B; font-size: 12px; padding-right: 10px;"
            )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._initial_ratio_applied:
            return
        self._initial_ratio_applied = True
        left = max(self._tool_dock.minimumWidth(), int(self.width() * 0.3))
        self.resizeDocks([self._tool_dock], [left], Qt.Orientation.Horizontal)

    # ------------------------------------------------------------------ #
    # 菜单栏
    # ------------------------------------------------------------------ #
    def _build_menu(self) -> None:
        menubar = self.menuBar()
        home_act = QAction(
            fa_icon("house", normal="#475569", active="#2563EB", size=15), "主页", self
        )
        home_act.triggered.connect(self._go_home)
        menubar.addAction(home_act)

        data_menu = menubar.addMenu("数据(&D)")
        data_menu.setIcon(fa_icon("database", normal="#475569", active="#2563EB", size=15))
        import_act = QAction(
            fa_icon("upload", normal="#475569", active="#2563EB", size=15),
            "导入已有标注数据集…",
            self,
        )
        import_act.triggered.connect(self._import_dataset)
        data_menu.addAction(import_act)

        view_menu = menubar.addMenu("视图(&V)")
        view_menu.setIcon(fa_icon("panel-left-close", normal="#475569", active="#2563EB", size=15))
        self._dock_toggle = self.left_dock_toggle_action()
        view_menu.addAction(self._dock_toggle)

        help_menu = menubar.addMenu("帮助(&H)")
        help_menu.setIcon(fa_icon("info", normal="#475569", active="#2563EB", size=15))
        about_act = QAction(
            fa_icon("info", normal="#475569", active="#2563EB", size=15),
            "关于(&A)",
            self,
        )
        about_act.triggered.connect(self._show_about)
        help_menu.addAction(about_act)

    # ------------------------------------------------------------------ #
    # 中央区域：启动首页 / 工作区
    # ------------------------------------------------------------------ #
    def _build_central(self) -> None:
        self._home_page = StartupPage()
        self._home_page.project_open_requested.connect(self._on_home_open_project)
        self._home_page.project_create_requested.connect(
            self._create_project_from_home
        )
        self._home_page.project_delete_requested.connect(
            self._delete_project_from_home
        )

        self._workspace = FlowWorkspace()
        self._workspace.sig_message.connect(self._on_workspace_message)
        self._workspace.sig_source_changed.connect(self._on_source_changed)

        self._central_stack = QStackedWidget()
        self._central_stack.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
        )
        self._central_stack.addWidget(self._home_page)
        self._central_stack.addWidget(self._workspace)
        self._central_stack.setCurrentWidget(self._home_page)
        self.setCentralWidget(self._central_stack)

    # ------------------------------------------------------------------ #
    # 左侧可折叠面板
    # ------------------------------------------------------------------ #
    def _build_dock(self) -> None:
        container = QWidget()
        container.setObjectName("sidePanel")
        container.setStyleSheet(
            "QWidget#sidePanel { background: #FFFFFF; border-right: 1px solid #E6EAF2; }"
        )
        root = QVBoxLayout(container)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # 左上角项目切换
        proj_row = QHBoxLayout()
        proj_row.setSpacing(8)
        proj_label = QLabel("项目")
        proj_label.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {TEXT_MUTED};"
        )
        proj_row.addWidget(proj_label)
        self.project_combo = QComboBox()
        self.project_combo.setToolTip("切换当前项目（自动保存当前流程与参数）")
        self.project_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.project_combo.setStyleSheet(
            "QComboBox { font-size: 12px; font-weight: 600; padding: 5px 26px 5px 10px;"
            " min-height: 18px; }"
        )
        self.project_combo.activated.connect(self._on_project_combo_activated)
        proj_row.addWidget(self.project_combo, 1)
        root.addLayout(proj_row)

        header = QHBoxLayout()
        header.setSpacing(8)
        flow_icon = QLabel()
        flow_icon.setPixmap(
            fa_icon("workflow", normal="#2563EB", size=16).pixmap(16, 16)
        )
        header.addWidget(flow_icon)
        title = QLabel("流程编排")
        title.setStyleSheet(
            "font-size: 14px; font-weight: 700; color: #0F172A;"
        )
        header.addWidget(title)
        header.addStretch()

        self.collapse_btn = QPushButton()
        self.collapse_btn.setIcon(
            fa_icon("panel-left-close", normal="#94A3B8", active="#0F172A", size=16)
        )
        self.collapse_btn.setFixedSize(28, 28)
        self.collapse_btn.setProperty("variant", "icon")
        self.collapse_btn.setToolTip(
            "收起左侧面板，让右侧全屏显示（视图菜单或 Ctrl+B 可重新展开）"
        )
        self.collapse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.collapse_btn.clicked.connect(self._collapse_panel)
        header.addWidget(self.collapse_btn)
        root.addLayout(header)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.run_btn = QPushButton("执行")
        self.run_btn.setIcon(
            fa_icon(
                "play",
                normal="#FFFFFF",
                active="#FFFFFF",
                on="#FFFFFF",
                disabled="#FFFFFF",
                size=14,
            )
        )
        self.run_btn.setProperty("variant", "success")
        self.run_btn.setToolTip(
            "执行当前工具流程（串行：层级从上到下，同层从左到右）"
        )
        self.run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_btn.setStyleSheet(
            "QPushButton { padding: 6px 10px; font-size: 12px; border-radius: 8px; }"
        )
        self.run_btn.clicked.connect(self._on_run_flow)
        actions.addWidget(self.run_btn, 1)

        self.add_tool_btn = QPushButton("添加工具")
        self.add_tool_btn.setIcon(
            fa_icon(
                "plus",
                normal="#FFFFFF",
                active="#FFFFFF",
                on="#FFFFFF",
                disabled="#FFFFFF",
                size=14,
            )
        )
        self.add_tool_btn.setProperty("variant", "primary")
        self.add_tool_btn.setToolTip("请先选择或创建项目")
        self.add_tool_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_tool_btn.setStyleSheet(
            "QPushButton { padding: 6px 10px; font-size: 12px; border-radius: 8px; }"
        )
        self.add_tool_btn.setEnabled(False)
        self.add_tool_btn.clicked.connect(self._show_tool_picker)
        actions.addWidget(self.add_tool_btn, 1)
        root.addLayout(actions)

        # 多分支：分支切换 + 新建 / 删除（各分支独立预处理链、标注集与导出）
        branch_row = QHBoxLayout()
        branch_row.setSpacing(6)
        branch_lbl = QLabel("分支")
        branch_lbl.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {TEXT_MUTED};"
        )
        branch_row.addWidget(branch_lbl)
        self.branch_combo = QComboBox()
        self.branch_combo.setToolTip(
            "切换当前分支：标注、预处理链、推理与导出均按分支隔离"
        )
        self.branch_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.branch_combo.setStyleSheet(
            "QComboBox { font-size: 12px; font-weight: 600; padding: 4px 22px 4px 8px;"
            " min-height: 18px; }"
        )
        self.branch_combo.currentIndexChanged.connect(self._on_branch_changed)
        branch_row.addWidget(self.branch_combo, 1)
        self.btn_branch_add = QPushButton()
        self.btn_branch_add.setIcon(
            fa_icon("plus", normal="#475569", active="#2563EB", size=14)
        )
        self.btn_branch_add.setFixedSize(28, 28)
        self.btn_branch_add.setProperty("variant", "icon")
        self.btn_branch_add.setToolTip("新建分支（可复用当前分支的人工标注）")
        self.btn_branch_add.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_branch_add.clicked.connect(self._on_branch_add)
        branch_row.addWidget(self.btn_branch_add)
        self.btn_branch_del = QPushButton()
        self.btn_branch_del.setIcon(
            fa_icon("trash", normal="#94A3B8", active="#DC2626", size=13)
        )
        self.btn_branch_del.setFixedSize(28, 28)
        self.btn_branch_del.setProperty("variant", "icon")
        self.btn_branch_del.setToolTip("删除当前分支（默认分支不可删除）")
        self.btn_branch_del.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_branch_del.clicked.connect(self._on_branch_delete)
        branch_row.addWidget(self.btn_branch_del)
        root.addLayout(branch_row)

        self.tool_flow_view = ToolFlowView()
        self.tool_flow_view.tool_clicked.connect(self.show_tool_in_panel)
        self.tool_flow_view.tool_added.connect(self.show_tool_in_panel)
        self.tool_flow_view.pipeline_changed.connect(self._on_pipeline_changed)
        self._workspace.attach_pipeline(self.tool_flow_view)
        root.addWidget(self.tool_flow_view, 1)

        dock = QDockWidget("工具流程", self)
        dock.setObjectName("toolDock")
        dock.setWidget(container)
        dock.setTitleBarWidget(QWidget())
        dock.setFeatures(QDockWidget.DockWidgetFeature(0))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self._tool_dock = dock
        dock.setMinimumWidth(220)

    def _on_run_flow(self) -> None:
        nodes = self.tool_flow_view.pipeline_nodes()
        if not nodes:
            self.statusBar().showMessage("请先向流程中添加工具", 3000)
            return
        self.tool_flow_view.fit_graph()
        self._sync.flush()
        self._workspace.flush_pending()
        self._workspace.run_flow(nodes)

    def _save_pipeline(self, pipeline: dict) -> None:
        if not self._current_project:
            return
        self._pm.api.update_pipeline(self._current_project["id"], pipeline)

    def _on_pipeline_changed(self) -> None:
        if self._loading_project or not self._current_project:
            return
        self._sync.submit("pipeline", self.tool_flow_view.pipeline())

    # ------------------------------------------------------------------ #
    # 多分支 UI
    # ------------------------------------------------------------------ #
    def _reload_branch_combo(self, selected: Optional[str] = None) -> None:
        self.branch_combo.blockSignals(True)
        self.branch_combo.clear()
        branches = self.tool_flow_view.branches()
        for branch in branches:
            self.branch_combo.addItem(branch.get("name", branch["id"]), branch["id"])
        target = selected or self.tool_flow_view.active_branch() or "default"
        idx = self.branch_combo.findData(target)
        if idx < 0 and self.branch_combo.count() > 0:
            idx = 0
        if idx >= 0:
            self.branch_combo.setCurrentIndex(idx)
        self.branch_combo.blockSignals(False)
        self._update_branch_buttons()

    def _update_branch_buttons(self) -> None:
        bid = self.branch_combo.currentData()
        has_project = bool(self._current_project)
        self.btn_branch_add.setEnabled(has_project)
        self.btn_branch_del.setEnabled(has_project and bid not in (None, "default"))

    def _on_branch_changed(self, _index: int) -> None:
        if self._loading_project or not self._current_project:
            return
        branch_id = self.branch_combo.currentData()
        if not branch_id:
            return
        if branch_id == self.tool_flow_view.active_branch():
            self._update_branch_buttons()
            return
        self._sync.flush()
        self._workspace.flush_pending()
        self.tool_flow_view.set_active_branch(branch_id)
        self._workspace.set_active_branch(branch_id)
        self._update_branch_buttons()

    def _on_branch_add(self) -> None:
        if not self._current_project:
            self.statusBar().showMessage("请先选择或创建项目", 3000)
            return
        name, ok = QInputDialog.getText(self, "新建分支", "分支名称：")
        if not ok:
            return
        name = (name or "").strip()
        if not name:
            return
        if any(b.get("name") == name for b in self.tool_flow_view.branches()):
            QMessageBox.warning(self, "提示", f"分支「{name}」已存在。")
            return
        source_branch = self.tool_flow_view.active_branch()
        self._sync.flush()
        self._workspace.flush_pending()
        branch = self.tool_flow_view.add_branch(name)
        if not branch:
            return
        self._sync.flush()  # 立即保存分支配置到后端，供复制标注等分支 API 使用
        copy_ans = QMessageBox.question(
            self,
            "复用已有标注",
            f"是否从当前分支「{self.tool_flow_view.branch_name(source_branch)}」"
            "复制人工标注到新分支？\n"
            "（复制后两分支标注互不污染；坐标仍为原图真值，导出时按新分支预处理链映射）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        copied = 0
        if copy_ans == QMessageBox.StandardButton.Yes:
            try:
                resp = self._pm.api.copy_branch_annotations(
                    self._current_project["id"],
                    branch["id"],
                    source_branch_id=source_branch,
                )
                copied = int(resp.get("copied", 0) or 0)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "复制标注失败", str(exc))
        new_branch_id = branch["id"]
        self.tool_flow_view.set_active_branch(new_branch_id)
        self._reload_branch_combo(selected=new_branch_id)
        self._workspace.set_branches(self.tool_flow_view.branches())
        self._workspace.set_active_branch(new_branch_id)
        tail = f"，已复制 {copied} 条人工标注" if copied else ""
        self.statusBar().showMessage(f"已新建分支「{name}」{tail}", 4000)

    def _on_branch_delete(self) -> None:
        if not self._current_project:
            self.statusBar().showMessage("请先选择或创建项目", 3000)
            return
        branch_id = self.branch_combo.currentData()
        if not branch_id or branch_id == "default":
            self.statusBar().showMessage("默认分支不可删除", 3000)
            return
        name = self.tool_flow_view.branch_name(branch_id)
        ret = QMessageBox.question(
            self,
            "删除分支",
            f"确定删除分支「{name}」吗？\n"
            "该分支的标注与流程节点将被删除（节点若存在会移回默认分支），无法恢复。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ret != QMessageBox.StandardButton.Yes:
            return
        self._sync.flush()
        self._workspace.flush_pending()
        try:
            resp = self._pm.api.delete_branch(self._current_project["id"], branch_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "删除失败", str(exc))
            return
        pipeline = resp.get("pipeline") or {"branches": [], "nodes": []}
        self._loading_project = True
        try:
            self.tool_flow_view.set_pipeline(pipeline)
            self._reload_branch_combo(selected="default")
            self._workspace.set_branches(self.tool_flow_view.branches())
            self._workspace.set_active_branch("default")
        finally:
            self._loading_project = False
        removed = int(resp.get("removed_annotations", 0) or 0)
        self.statusBar().showMessage(
            f"已删除分支「{name}」" + (f"，清除标注 {removed} 条" if removed else ""),
            4000,
        )

    def closeEvent(self, event) -> None:
        self._workspace.flush_pending()
        self._sync.flush()
        super().closeEvent(event)

    def _on_workspace_message(self, text: str, timeout: int) -> None:
        self.statusBar().showMessage(text, timeout)

    def _import_dataset(self) -> None:
        if not self._current_project:
            self.statusBar().showMessage("请先选择或创建项目", 3000)
            return
        folder = QFileDialog.getExistingDirectory(
            self, "选择要导入的数据集目录", self._current_project.get("root_dir", "") or ""
        )
        if not folder:
            return
        formats = [
            ("自动检测", "auto"),
            ("YOLO（det / seg）", "yolo"),
            ("COCO（det / seg）", "coco"),
            ("Pascal VOC", "voc"),
            ("PaddleOCR（det / rec）", "paddleocr"),
        ]
        labels = [f[0] for f in formats]
        choice, ok = QInputDialog.getItem(
            self, "导入标注数据集", "选择数据集格式：", labels, 0, False
        )
        if not ok:
            return
        fmt = dict(zip(labels, [f[1] for f in formats])).get(choice, "auto")
        try:
            report = self._pm.api.import_dataset(
                self._current_project["id"], folder, format=fmt
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        self._sync.flush()
        self._workspace.session.refresh_from_api(preserve_current=True)
        self._workspace.refresh_all()
        self._update_title()
        warn_lines = "\n".join(report.get("warnings", [])[:8])
        box = QMessageBox(self)
        box.setWindowTitle("导入完成")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(report.get("summary", "导入完成"))
        if warn_lines:
            box.setDetailedText(warn_lines)
        box.exec()
        self.statusBar().showMessage(report.get("summary", "导入完成"), 5000)

    def _collapse_panel(self) -> None:
        self._tool_dock.hide()
        self.statusBar().showMessage(
            "左侧面板已收起（视图菜单或 Ctrl+B 可重新展开）", 3000
        )

    def left_dock_toggle_action(self) -> QAction:
        act = QAction(
            fa_icon("panel-left-close", normal="#475569", active="#2563EB", size=15),
            "切换左侧面板",
            self,
        )
        act.setShortcut(QKeySequence("Ctrl+B"))
        act.setCheckable(True)
        act.setChecked(True)
        act.toggled.connect(self._tool_dock.setVisible)
        self._tool_dock.visibilityChanged.connect(act.setChecked)
        return act

    # ------------------------------------------------------------------ #
    # 工具选择面板
    # ------------------------------------------------------------------ #
    def _show_tool_picker(self) -> None:
        if not self._current_project:
            self.statusBar().showMessage("请先选择或创建项目", 3000)
            return

        picker = ToolPanel(self)
        picker.tool_clicked.connect(self._on_tool_added)

        self._tool_picker_panel = QDialog(self, Qt.WindowType.Popup)
        self._tool_picker_panel.setWindowFlags(
            Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint
        )
        lay = QVBoxLayout(self._tool_picker_panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(picker)
        self._tool_picker_panel.resize(380, 488)
        pos = self.add_tool_btn.mapToGlobal(QPoint(0, self.add_tool_btn.height() + 6))
        self._tool_picker_panel.move(pos)
        self._tool_picker_panel.show()

    def _on_tool_added(self, tool_id: str) -> None:
        if self._tool_picker_panel:
            self._tool_picker_panel.close()
            self._tool_picker_panel = None

        if not tool_id:
            return
        try:
            meta = get_tool(tool_id)
        except KeyError:
            self.statusBar().showMessage(f"未知工具：{tool_id}", 3000)
            return
        if not self._current_project:
            self.statusBar().showMessage("请先选择或创建项目", 3000)
            return

        instance_id = self.tool_flow_view.add_tool_to_flow(tool_id)
        if not instance_id:
            return
        self._workspace.activate_node(instance_id, tool_id, meta.get("name", tool_id))
        self.statusBar().showMessage(f"已添加：{meta.get('name', tool_id)}", 2500)

    def _flow_tool_ids(self) -> List[str]:
        return self.tool_flow_view.tool_ids()

    def show_tool_in_panel(self, instance_id: str, tool_id: str, name: str = "") -> None:
        try:
            meta = get_tool(tool_id)
        except KeyError:
            return
        self._workspace.activate_node(
            instance_id, tool_id, name or meta.get("name", tool_id)
        )

    # ------------------------------------------------------------------ #
    # 项目初始化
    # ------------------------------------------------------------------ #
    def _reload_project_combo(self, selected: Optional[str] = None) -> None:
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        for p in self._projects:
            self.project_combo.addItem(p.get("name", ""), p.get("id"))
        if selected:
            idx = self.project_combo.findText(selected)
            if idx >= 0:
                self.project_combo.setCurrentIndex(idx)
        self.project_combo.blockSignals(False)

    def _on_project_combo_activated(self, index: int) -> None:
        name = self.project_combo.itemText(index)
        cur = self._current_project.get("name") if self._current_project else None
        if not name or name == cur:
            return
        self._on_project_switched(name)

    def _refresh_home_projects(self, select: Optional[str] = None) -> None:
        try:
            self._projects = self._pm.list_projects()
        except Exception:
            self._projects = []
        self._home_page.set_projects(self._projects, select=select)

    def _show_home(self) -> None:
        self._central_stack.setCurrentWidget(self._home_page)
        self._tool_dock.hide()
        self._dock_toggle.setEnabled(False)
        self.add_tool_btn.setEnabled(False)
        self.btn_branch_add.setEnabled(False)
        self.btn_branch_del.setEnabled(False)
        self.save_status_label.setText("")
        self.setWindowTitle("AI 标注训练软件")
        self.statusBar().showMessage(
            "请选择项目：双击左侧列表进入，或点击下方「＋ 新建项目」创建", 4000
        )

    def _go_home(self) -> None:
        self._workspace.flush_pending()
        self._sync.flush()
        current_name = (
            self._current_project.get("name") if self._current_project else None
        )
        self._refresh_home_projects(select=current_name)
        if self._current_project is not None:
            self._current_project = None
            self._workspace.reset()
            self.tool_flow_view.set_pipeline({"schema_version": 2, "nodes": []})
            self._reload_branch_combo(selected="default")
            self.add_tool_btn.setEnabled(False)
        self._show_home()

    def _show_workspace(self) -> None:
        self._central_stack.setCurrentWidget(self._workspace)
        self._tool_dock.show()
        self._dock_toggle.setEnabled(True)
        if not self._dock_toggle.isChecked():
            self._dock_toggle.blockSignals(True)
            self._dock_toggle.setChecked(True)
            self._dock_toggle.blockSignals(False)

    def _on_home_open_project(self, name: str) -> None:
        self._on_project_switched(name)

    def _init_project(self) -> None:
        self._refresh_home_projects()
        self._current_project = None
        self._update_title()
        self._show_home()

    def _on_project_switched(self, name: str) -> None:
        # 切换项目前先保存旧项目的待同步流程修改与标注增量
        self._workspace.flush_pending()
        self._sync.flush()
        try:
            self._projects = self._pm.list_projects()
        except Exception:
            self._projects = []
        project = next((p for p in self._projects if p["name"] == name), None)
        if not project:
            return

        self._loading_project = True
        try:
            self._current_project = project
            self.add_tool_btn.setEnabled(True)
            self._reload_project_combo(selected=name)

            pipeline = project.get("pipeline") or {}
            if not (pipeline.get("nodes") if isinstance(pipeline, dict) else None):
                tool_ids = project.get("tool_ids") or []
                pipeline = {
                    "schema_version": 1,
                    "nodes": [
                        {"id": f"n{i + 1}", "tool_id": tid, "params": {},
                         "level": i, "order": 0}
                        for i, tid in enumerate(tool_ids)
                    ],
                }
            self.tool_flow_view.set_pipeline(pipeline)
            self._reload_branch_combo(selected=self.tool_flow_view.active_branch())

            self._workspace.bind_project(
                project["id"],
                source_folder=project.get("source_folder", ""),
                root_dir=project.get("root_dir", ""),
                branches=self.tool_flow_view.branches(),
                active_branch=self.tool_flow_view.active_branch(),
            )
            self._show_workspace()
            self._update_title()
            self.statusBar().showMessage(f"已切换到项目：{name}", 3000)
        finally:
            self._loading_project = False

    def _create_project_from_home(self) -> None:
        try:
            templates = self._pm.api.list_templates() or []
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self,
                "无法连接后端",
                f"无法连接后端服务：{exc}\n\n"
                "请通过 start.bat / python start.py 启动程序，"
                "或确认后端服务已正常运行。",
            )
            return
        dlg = NewProjectDialog(templates, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name = dlg.project_name()
        if not name:
            return
        if not is_valid_name(name):
            QMessageBox.warning(
                self, "提示", "项目名称不能包含 \\ / : * ? \" < > | 等字符。"
            )
            return
        try:
            exists = self._pm.exists(name)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self, "无法连接后端", f"检查项目失败：{exc}\n请确认后端服务正在运行。"
            )
            return
        if exists:
            QMessageBox.information(self, "提示", f"项目「{name}」已存在。")
            return
        template_id = dlg.template_id()
        try:
            project = self._pm.create_project(name, template=template_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "失败", f"创建项目失败：{exc}")
            return
        self._refresh_home_projects(select=project["name"])
        tpl_tail = f"（模板：{template_id}）" if template_id else ""
        self.statusBar().showMessage(
            f"已创建项目「{name}」{tpl_tail}，双击左侧项目进入工作区", 4000
        )

    def _delete_project_from_home(self, name: str) -> None:
        try:
            projects = self._pm.list_projects()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self, "无法连接后端", f"读取项目列表失败：{exc}\n请确认后端服务正在运行。"
            )
            return
        proj = next((p for p in projects if p.get("name") == name), None)
        if not proj:
            QMessageBox.warning(self, "提示", f"未找到项目「{name}」。")
            self._refresh_home_projects()
            return
        pid = int(proj.get("id") or 0)
        root_dir = str(proj.get("root_dir") or "").strip()

        ret = QMessageBox.question(
            self,
            "删除项目",
            f"确定要删除项目「{name}」吗？\n"
            "项目记录及其标签、流程配置与标注数据将一并删除，且无法恢复。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ret != QMessageBox.StandardButton.Yes:
            return

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("删除项目")
        box.setText(
            f"请选择项目「{name}」的本地目录处理方式：\n"
            f"{root_dir or '（未记录本地目录）'}"
        )
        keep_btn = box.addButton(
            "仅删除项目记录（保留本地目录）", QMessageBox.ButtonRole.AcceptRole
        )
        rm_btn = None
        if root_dir and os.path.isdir(os.path.abspath(root_dir)):
            rm_btn = box.addButton(
                "同时删除本地目录（不可恢复）", QMessageBox.ButtonRole.DestructiveRole
            )
        cancel_btn = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep_btn)
        box.setEscapeButton(cancel_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is None or clicked is cancel_btn:
            return
        delete_files = rm_btn is not None and clicked is rm_btn

        try:
            self._pm.delete_project(pid, delete_files=delete_files)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "删除失败", f"删除项目失败：{exc}")
            return

        if self._current_project and self._current_project.get("id") == pid:
            self._sync.flush()
            self._current_project = None
            self._workspace.reset()
            self.tool_flow_view.set_pipeline({"schema_version": 2, "nodes": []})
            self._reload_branch_combo(selected="default")
            self.add_tool_btn.setEnabled(False)
            self.save_status_label.setText("")
            self._update_title()
        self._refresh_home_projects()
        self.statusBar().showMessage(f"项目「{name}」已删除", 3000)

    def _on_source_changed(self, folder: str) -> None:
        if self._current_project:
            self._pm.update_project(
                self._current_project["id"],
                source_folder=folder,
            )
            self._current_project["source_folder"] = folder

    def _update_title(self) -> None:
        if self._current_project:
            self.setWindowTitle(
                f"AI 标注训练软件 — {self._current_project['name']}"
            )
        else:
            self.setWindowTitle("AI 标注训练软件")

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "关于 AI 标注训练软件",
            "AI 标注训练软件 v1.0\n\n"
            "基于 FastAPI + PyQt6 + SQLite 架构\n"
            "前后端分离的智能标注工具。",
        )