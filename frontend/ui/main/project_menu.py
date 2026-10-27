"""项目管理菜单：以 project 目录为数据源（每次展开重新扫描）。

- 项目列表来自 :class:`ProjectManager` 扫描结果，不再维护内存列表；
- 点击项目名即切换当前项目；
- 「＋ 新建项目…」在 project 目录下创建项目文件夹与 config.json；
- 目录内暂无项目时展示「（暂无项目）」占位。
"""
from __future__ import annotations

from typing import List, Optional

from PyQt6.QtCore import QUrl, pyqtSignal
from PyQt6.QtGui import QAction, QActionGroup, QDesktopServices
from PyQt6.QtWidgets import QInputDialog, QMenu, QMessageBox

from frontend.project_manager import ProjectManager, is_valid_name

_HINT = "在 project 目录下未检测到项目，请点击「＋ 新建项目…」创建。"


class ProjectMenu(QMenu):
    """项目管理菜单（目录驱动，动态重建）。"""

    project_switched = pyqtSignal(str)  # 项目名
    project_created = pyqtSignal(str)  # 项目名

    def __init__(self, manager: ProjectManager, parent=None) -> None:
        super().__init__("项目管理(&P)", parent)
        self._pm = manager
        self._current: Optional[str] = None
        self.aboutToShow.connect(self._rebuild)

    # -- 状态 -- #
    def set_current(self, name: Optional[str]) -> None:
        self._current = name or None

    def current(self) -> Optional[str]:
        return self._current

    def projects(self) -> List[str]:
        return [p["name"] for p in self._pm.list_projects()]

    # -- 动态构建 -- #
    def _rebuild(self) -> None:
        self.clear()
        all_projects = self._pm.list_projects()
        names = [p["name"] for p in all_projects]
        if self._current not in names:
            self._current = None

        if not names:
            empty = self.addAction("（暂无项目）")
            empty.setEnabled(False)
        else:
            group = QActionGroup(self)
            group.setExclusive(True)
            for name in names:
                act = QAction(name, self)
                act.setCheckable(True)
                act.setChecked(name == self._current)
                act.triggered.connect(
                    lambda checked=False, n=name: self._switch(n)
                )
                group.addAction(act)
                self.addAction(act)

        self.addSeparator()

        add_act = self.addAction("＋ 新建项目…")
        add_act.triggered.connect(self._add_project)

        open_act = self.addAction("📂 打开项目目录")
        open_act.setEnabled(self._current is not None)
        open_act.triggered.connect(self._open_project_dir)

    # -- 操作 -- #
    def _switch(self, name: str) -> None:
        self._current = name
        self.project_switched.emit(name)

    def _open_project_dir(self) -> None:
        if not self._current:
            return
        import os
        backend_data = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "..", "backend", "data"
        )
        if os.path.isdir(backend_data):
            QDesktopServices.openUrl(QUrl.fromLocalFile(backend_data))
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.expanduser("~")))

    def _add_project(self) -> None:
        name, ok = QInputDialog.getText(self, "新建项目", "请输入项目名称：")
        if not ok:
            return
        name = (name or "").strip()
        if not name:
            return
        if not is_valid_name(name):
            QMessageBox.warning(
                self, "提示", "项目名称不能包含 \\ / : * ? \" < > | 等字符。"
            )
            return
        if self._pm.exists(name):
            QMessageBox.information(self, "提示", f"项目「{name}」已存在。")
            return

        try:
            project = self._pm.create_project(name)
        except Exception as exc:
            QMessageBox.critical(self, "失败", f"创建项目失败：{exc}")
            return

        self._current = project["name"]
        self.project_created.emit(project["name"])
        self.project_switched.emit(project["name"])