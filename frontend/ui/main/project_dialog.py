"""启动时的项目选择 / 创建对话框。

初始化流程：
    1. 扫描 project 目录下的全部项目并列出；
    2. 目录下没有项目时提示用户「＋ 新建项目」（必须在 project 目录生成项目文件夹与 config.json）；
    3. 用户选中并打开后才算确定当前项目 —— 未选择项目时不允许添加工具。
"""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from frontend.project_manager import ProjectManager, is_valid_name

_HINT_STYLE = (
    "font-size: 12px; color: #475569; background: #EFF6FF;"
    " border: 1px solid #BFDBFE; border-radius: 8px; padding: 10px;"
)
_LIST_STYLE = """
QListWidget { border: 1px solid #E2E8F0; border-radius: 8px; padding: 4px;
  font-size: 13px; }
QListWidget::item { padding: 6px 8px; border-radius: 4px; }
QListWidget::item:selected { background: #DBEAFE; color: #1D4ED8; }
"""
_BTN_PRIMARY = """
QPushButton { background: #2563EB; color: white; border: none; border-radius: 6px;
  padding: 6px 16px; font-size: 13px; font-weight: 600; }
QPushButton:hover { background: #1D4ED8; }
QPushButton:pressed { background: #1E40AF; }
QPushButton:disabled { background: #CBD5E1; color: #F8FAFC; }
"""
_BTN_PLAIN = """
QPushButton { background: #FFFFFF; color: #334155; border: 1px solid #E2E8F0;
  border-radius: 6px; padding: 6px 16px; font-size: 13px; }
QPushButton:hover { background: #F1F5F9; }
"""


class ProjectStartupDialog(QDialog):
    """列出已有项目并支持新建，确认后返回选中的项目名。"""

    def __init__(self, manager: ProjectManager, parent=None) -> None:
        super().__init__(parent)
        self._pm = manager
        self._selected: Optional[str] = None

        self.setWindowTitle("选择项目")
        self.setMinimumSize(420, 320)
        self.setStyleSheet("QDialog { background: #FFFFFF; }")

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        title = QLabel("选择当前项目")
        title.setStyleSheet(
            "font-size: 16px; font-weight: 700; color: #0F172A;"
        )
        root.addWidget(title)

        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet(_HINT_STYLE)
        root.addWidget(self.hint)

        self.list_widget = QListWidget()
        self.list_widget.setStyleSheet(_LIST_STYLE)
        self.list_widget.itemDoubleClicked.connect(self._accept_current)
        self.list_widget.itemSelectionChanged.connect(self._sync_open_enabled)
        root.addWidget(self.list_widget, 1)

        btns = QHBoxLayout()
        btns.addStretch()
        self.new_btn = QPushButton("＋ 新建项目")
        self.new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_btn.setStyleSheet(_BTN_PLAIN)
        self.new_btn.clicked.connect(self._create_project)
        btns.addWidget(self.new_btn)

        self.open_btn = QPushButton("打开")
        self.open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_btn.setStyleSheet(_BTN_PRIMARY)
        self.open_btn.clicked.connect(self._accept_current)
        btns.addWidget(self.open_btn)

        cancel_btn = QPushButton("取消")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.setStyleSheet(_BTN_PLAIN)
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(cancel_btn)
        root.addLayout(btns)

        self._reload()

    # ------------------------------------------------------------------ #
    def _reload(self, select: Optional[str] = None) -> None:
        projects = self._pm.list_projects()
        names = [p["name"] for p in projects]
        self.list_widget.clear()
        self.list_widget.addItems(names)

        if not names:
            self.hint.setText("数据库中暂无项目，请点击「＋ 新建项目」创建。")
        else:
            self.hint.setText("双击项目或选中后点击「打开」进入该项目。")

        target = select if select in names else (names[0] if names else None)
        if target:
            for i in range(self.list_widget.count()):
                if self.list_widget.item(i).text() == target:
                    self.list_widget.setCurrentRow(i)
                    break
        self._sync_open_enabled()

    def _sync_open_enabled(self) -> None:
        self.open_btn.setEnabled(self.list_widget.currentItem() is not None)

    def _accept_current(self) -> None:
        item = self.list_widget.currentItem()
        if item is None:
            return
        self._selected = item.text()
        self.accept()

    def _create_project(self) -> None:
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
        self._reload(select=project["name"])

    # ------------------------------------------------------------------ #
    def selected_project(self) -> Optional[str]:
        return self._selected