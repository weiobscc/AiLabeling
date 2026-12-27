"""项目管理菜单：以 project 目录为数据源（每次展开重新扫描）。

- 项目列表来自 :class:`ProjectManager` 扫描结果，不再维护内存列表；
- 点击项目名即切换当前项目；
- 「＋ 新建项目…」在 project 目录下创建项目文件夹与 config.json；
- 目录内暂无项目时展示「（暂无项目）」占位。
"""
from __future__ import annotations

import os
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
    project_deleted = pyqtSignal(int)  # 项目 id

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

        del_act = self.addAction("删除当前项目…")
        del_act.setEnabled(self._current is not None)
        del_act.triggered.connect(self._delete_project)

    # -- 操作 -- #
    def _switch(self, name: str) -> None:
        self._current = name
        self.project_switched.emit(name)

    def _current_project(self) -> Optional[dict]:
        if not self._current:
            return None
        try:
            projects = self._pm.list_projects()
        except Exception:
            return None
        return next((p for p in projects if p.get("name") == self._current), None)

    def _open_project_dir(self) -> None:
        proj = self._current_project()
        if not proj:
            QMessageBox.warning(self, "提示", "未找到当前项目的记录，无法打开目录。")
            return
        root_dir = str(proj.get("root_dir") or "").strip()
        if not root_dir:
            QMessageBox.warning(
                self, "提示", f"项目「{self._current}」未记录本地目录，无法打开。"
            )
            return
        root_dir = os.path.abspath(root_dir)
        if not os.path.isdir(root_dir):
            QMessageBox.warning(
                self, "提示", f"项目本地目录不存在：\n{root_dir}"
            )
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(root_dir))

    def _delete_project(self) -> None:
        proj = self._current_project()
        if not proj:
            QMessageBox.warning(self, "提示", "未找到当前项目的记录，无法删除。")
            return
        name = str(proj.get("name") or self._current)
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
        self._current = None
        self.project_deleted.emit(pid)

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