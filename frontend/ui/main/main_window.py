"""AI 标注训练软件主窗口 —— 前端 PyQt6 桌面客户端。

通过 HTTP API 与后端 FastAPI 服务通信。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QAction, QCursor, QKeySequence
from PyQt6.QtWidgets import (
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
    QVBoxLayout,
    QWidget,
)

from frontend.core.sync import SyncQueue
from frontend.project_manager import ProjectManager
from frontend.tools_registry import get_tool, init_from_api
from frontend.ui.common.tool_flow_view import ToolFlowView
from frontend.ui.common.tool_panel import ToolPanel
from frontend.ui.main.project_dialog import ProjectStartupDialog
from frontend.ui.main.project_menu import ProjectMenu
from frontend.ui.parts.flow_workspace import FlowWorkspace

_STYLE = """
QMenuBar {
    background: #FFFFFF;
    color: #1E293B;
    font-size: 13px;
    border-bottom: 1px solid #E2E8F0;
}
QMenuBar::item {
    background: transparent;
    padding: 6px 14px;
}
QMenuBar::item:selected { background: #F1F5F9; border-radius: 4px; }
QMenuBar::item:pressed { background: #DBEAFE; color: #1D4ED8; }
QMenu {
    background: #FFFFFF;
    color: #1E293B;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 6px;
    font-size: 13px;
}
QMenu::item { padding: 7px 26px 7px 18px; border-radius: 4px; }
QMenu::item:selected { background: #DBEAFE; color: #1D4ED8; }
QMenu::item:disabled { color: #94A3B8; }
QMenu::separator { height: 1px; background: #E2E8F0; margin: 5px 10px; }
QStatusBar { background: #F8FAFC; color: #64748B; }
QToolTip { background: #0F172A; color: #E2E8F0; border: none; padding: 4px 8px; }
"""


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
        self.setStyleSheet(_STYLE)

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
        self.project_menu = ProjectMenu(self._pm, self)
        self.project_menu.project_switched.connect(self._on_project_switched)
        self.project_menu.project_created.connect(self._on_project_created)
        self.project_menu.project_deleted.connect(self._on_project_deleted)
        menubar.addMenu(self.project_menu)

        data_menu = menubar.addMenu("数据(&D)")
        import_act = QAction("导入已有标注数据集…", self)
        import_act.triggered.connect(self._import_dataset)
        data_menu.addAction(import_act)

        view_menu = menubar.addMenu("视图(&V)")
        self._dock_toggle = self.left_dock_toggle_action()
        view_menu.addAction(self._dock_toggle)

        help_menu = menubar.addMenu("帮助(&H)")
        about_act = QAction("关于(&A)", self)
        about_act.triggered.connect(self._show_about)
        help_menu.addAction(about_act)

    # ------------------------------------------------------------------ #
    # 右侧工作区
    # ------------------------------------------------------------------ #
    def _build_central(self) -> None:
        self._workspace = FlowWorkspace()
        self._workspace.sig_message.connect(self._on_workspace_message)
        self._workspace.sig_source_changed.connect(self._on_source_changed)
        self.setCentralWidget(self._workspace)

    # ------------------------------------------------------------------ #
    # 左侧可折叠面板
    # ------------------------------------------------------------------ #
    def _build_dock(self) -> None:
        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        # 左上角项目切换
        proj_row = QHBoxLayout()
        proj_row.setSpacing(6)
        proj_label = QLabel("项目")
        proj_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #64748B;")
        proj_row.addWidget(proj_label)
        self.project_combo = QComboBox()
        self.project_combo.setToolTip("切换当前项目（自动保存当前流程与参数）")
        self.project_combo.setStyleSheet(
            "QComboBox { border: 1px solid #CBD5E1; border-radius: 6px;"
            " padding: 3px 8px; font-size: 12px; background: #FFFFFF; }"
        )
        self.project_combo.activated.connect(self._on_project_combo_activated)
        proj_row.addWidget(self.project_combo, 1)
        root.addLayout(proj_row)

        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel("流程标注")
        title.setStyleSheet(
            "font-size: 13px; font-weight: 700; color: #334155;"
        )
        header.addWidget(title)
        header.addStretch()

        self.run_btn = QPushButton("▶ 执行")
        self.run_btn.setToolTip("执行当前工具流程")
        self.run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_btn.setStyleSheet(
            "QPushButton { background: #10B981; color: white; border: none;"
            " border-radius: 6px; padding: 4px 12px; font-size: 12px;"
            " font-weight: 600; }"
            "QPushButton:hover { background: #059669; }"
            "QPushButton:pressed { background: #047857; }"
        )
        self.run_btn.clicked.connect(self._on_run_flow)
        header.addWidget(self.run_btn)

        self.add_tool_btn = QPushButton("＋ 添加工具")
        self.add_tool_btn.setToolTip("请先选择或创建项目")
        self.add_tool_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_tool_btn.setStyleSheet(
            "QPushButton { background: #2563EB; color: white; border: none;"
            " border-radius: 6px; padding: 4px 12px; font-size: 12px;"
            " font-weight: 600; }"
            "QPushButton:hover { background: #1D4ED8; }"
            "QPushButton:pressed { background: #1E40AF; }"
            "QPushButton:disabled { background: #CBD5E1; color: #F8FAFC; }"
        )
        self.add_tool_btn.setEnabled(False)
        self.add_tool_btn.clicked.connect(self._show_tool_picker)
        header.addWidget(self.add_tool_btn)

        self.collapse_btn = QPushButton("◀")
        self.collapse_btn.setFixedSize(22, 22)
        self.collapse_btn.setToolTip(
            "收起左侧面板，让右侧全屏显示（视图菜单或 Ctrl+B 可重新展开）"
        )
        self.collapse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.collapse_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #94A3B8;"
            " border: none; border-radius: 6px; font-size: 11px; }"
            "QPushButton:hover { background: #E2E8F0; color: #0F172A; }"
            "QPushButton:pressed { background: #CBD5E1; }"
        )
        self.collapse_btn.clicked.connect(self._collapse_panel)
        header.addWidget(self.collapse_btn)
        root.addLayout(header)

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
        dock.setMinimumWidth(300)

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
        act = QAction("切换左侧面板", self)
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
        self._tool_picker_panel.resize(360, 440)
        pos = self.add_tool_btn.mapToGlobal(QPoint(0, self.add_tool_btn.height() + 4))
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

    def _init_project(self) -> None:
        try:
            self._projects = self._pm.list_projects()
        except Exception:
            self._projects = []

        if not self._projects:
            dlg = ProjectStartupDialog(self._pm, self)
            if dlg.exec() == QDialog.DialogCode.Accepted:
                name = dlg.selected_project()
                if name:
                    self._on_project_switched(name)
            else:
                self._reload_project_combo()
                return
        else:
            name = self._projects[0]["name"]
            self._on_project_switched(name)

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
            self.project_menu.set_current(name)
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

            self._workspace.bind_project(
                project["id"],
                source_folder=project.get("source_folder", ""),
                root_dir=project.get("root_dir", ""),
            )
            self._update_title()
            self.statusBar().showMessage(f"已切换到项目：{name}", 3000)
        finally:
            self._loading_project = False

    def _on_project_created(self, name: str) -> None:
        try:
            self._projects = self._pm.list_projects()
        except Exception:
            self._projects = []
        self._on_project_switched(name)

    def _on_project_deleted(self, project_id: int) -> None:
        self._sync.flush()
        if self._current_project and self._current_project.get("id") == project_id:
            self._current_project = None
            self.project_menu.set_current(None)
            self._workspace.reset()
            self.tool_flow_view.set_pipeline({"schema_version": 1, "nodes": []})
            self.add_tool_btn.setEnabled(False)
            self._update_title()
            self.save_status_label.setText("")
        try:
            self._projects = self._pm.list_projects()
        except Exception:
            self._projects = []
        if self._projects:
            self._on_project_switched(self._projects[0]["name"])
        else:
            self._reload_project_combo()
            self.statusBar().showMessage("项目已删除，可新建项目", 3000)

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