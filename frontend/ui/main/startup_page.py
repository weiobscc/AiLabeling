"""主窗口内嵌的启动首页：展示软件信息与已有项目列表（双击进入）。"""
from __future__ import annotations

from typing import List, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

_STYLE = """
QWidget#startupPage { background: #F8FAFC; }
QFrame#infoCard {
    background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
        stop: 0 #0F766E, stop: 1 #1D4ED8);
    border: none;
    border-radius: 14px;
}
QFrame#card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}
QListWidget#projectList {
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    background: #FFFFFF;
    font-size: 13px;
    outline: none;
}
QListWidget#projectList::item {
    padding: 8px 10px;
    border-radius: 6px;
}
QListWidget#projectList::item:hover { background: #F1F5F9; }
QListWidget#projectList::item:selected {
    background: #CCFBF1;
    color: #0F766E;
}
QPushButton#homeNewBtn {
    background: #0F766E;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#homeNewBtn:hover { background: #0D9488; }
QPushButton#homeNewBtn:pressed { background: #115E59; }
QPushButton#homeDelBtn {
    background: #FFFFFF;
    color: #DC2626;
    border: 1px solid #FCA5A5;
    border-radius: 6px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#homeDelBtn:hover { background: #FEF2F2; }
QPushButton#homeDelBtn:disabled {
    background: #F8FAFC;
    color: #CBD5E1;
    border-color: #E2E8F0;
}
"""


class StartupPage(QWidget):
    """启动首页：上方软件信息（3），下方左项目列表（3）/ 右预留区（7）（7）。"""

    project_open_requested = pyqtSignal(str)  # 项目名
    project_create_requested = pyqtSignal()
    project_delete_requested = pyqtSignal(str)  # 项目名

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("startupPage")
        self.setStyleSheet(_STYLE)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        # 第一层（4）：软件信息
        info_card = QFrame()
        info_card.setObjectName("infoCard")
        info_lay = QVBoxLayout(info_card)
        info_lay.setContentsMargins(34, 26, 34, 26)
        info_lay.setSpacing(10)

        title = QLabel("AI 标注训练软件")
        title.setStyleSheet(
            "font-size: 30px; font-weight: 800; color: #FFFFFF; background: transparent;"
        )
        info_lay.addWidget(title)

        subtitle = QLabel(
            "通用图片标注 · 传统预处理 · 标准数据集导出与导入 · 训练数据准备一体化平台"
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(
            "font-size: 14px; color: rgba(255, 255, 255, 0.92); background: transparent;"
        )
        info_lay.addWidget(subtitle)

        features = QLabel(
            "矩形 / 多边形 / 画笔 / OCR 文本标注　·　"
            "YOLO / COCO / PaddleOCR 数据集互通　·　训练池与训练环境管理"
        )
        features.setWordWrap(True)
        features.setStyleSheet(
            "font-size: 12px; color: rgba(255, 255, 255, 0.78); background: transparent;"
        )
        info_lay.addWidget(features)
        info_lay.addStretch()

        version = QLabel("v1.0 · FastAPI + PyQt6 + SQLite")
        version.setStyleSheet(
            "font-size: 11px; color: rgba(255, 255, 255, 0.65); background: transparent;"
        )
        info_lay.addWidget(version)

        # 第二层（6）：左右 3 : 7
        bottom = QWidget()
        bottom_lay = QHBoxLayout(bottom)
        bottom_lay.setContentsMargins(0, 0, 0, 0)
        bottom_lay.setSpacing(16)

        # 左（3）：已有项目列表
        project_card = QFrame()
        project_card.setObjectName("card")
        project_lay = QVBoxLayout(project_card)
        project_lay.setContentsMargins(16, 14, 16, 16)
        project_lay.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(8)
        head_title = QLabel("已有项目")
        head_title.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #0F172A; background: transparent;"
        )
        head.addWidget(head_title)
        head.addStretch()
        self.count_label = QLabel("0 个项目")
        self.count_label.setStyleSheet(
            "font-size: 12px; color: #64748B; background: transparent;"
        )
        head.addWidget(self.count_label)
        project_lay.addLayout(head)

        self.hint_label = QLabel("")
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(
            "font-size: 12px; color: #64748B; background: #F8FAFC;"
            " border: 1px solid #E2E8F0; border-radius: 6px; padding: 8px;"
        )
        project_lay.addWidget(self.hint_label)

        self.project_list = QListWidget()
        self.project_list.setObjectName("projectList")
        self.project_list.setToolTip("双击项目进入工作区")
        self.project_list.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.project_list.itemSelectionChanged.connect(self._sync_delete_enabled)
        project_lay.addWidget(self.project_list, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_new = QPushButton("＋ 新建项目")
        self.btn_new.setObjectName("homeNewBtn")
        self.btn_new.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_new.clicked.connect(self.project_create_requested.emit)
        btn_row.addWidget(self.btn_new, 1)
        self.btn_delete = QPushButton("删除项目")
        self.btn_delete.setObjectName("homeDelBtn")
        self.btn_delete.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete.setToolTip("删除左侧选中的项目")
        self.btn_delete.setEnabled(False)
        self.btn_delete.clicked.connect(self._on_delete_clicked)
        btn_row.addWidget(self.btn_delete, 1)
        project_lay.addLayout(btn_row)

        # 右（7）：预留区域
        reserve_card = QFrame()
        reserve_card.setObjectName("card")
        reserve_lay = QVBoxLayout(reserve_card)
        reserve_lay.setContentsMargins(24, 24, 24, 24)
        reserve_lay.setSpacing(8)
        reserve_lay.addStretch()
        reserve_title = QLabel("预留区域")
        reserve_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        reserve_title.setStyleSheet(
            "font-size: 16px; font-weight: 600; color: #94A3B8; background: transparent;"
        )
        reserve_lay.addWidget(reserve_title)
        reserve_tip = QLabel("后续可放置项目概览、最近使用、公告或模板入口等内容")
        reserve_tip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        reserve_tip.setWordWrap(True)
        reserve_tip.setStyleSheet(
            "font-size: 12px; color: #CBD5E1; background: transparent;"
        )
        reserve_lay.addWidget(reserve_tip)
        reserve_lay.addStretch()

        bottom_lay.addWidget(project_card, 3)
        bottom_lay.addWidget(reserve_card, 7)

        root.addWidget(info_card, 3)
        root.addWidget(bottom, 7)

    # ------------------------------------------------------------------ #
    def set_projects(self, projects: List[dict], select: Optional[str] = None) -> None:
        self.project_list.blockSignals(True)
        try:
            self.project_list.clear()
            names: List[str] = []
            for proj in projects or []:
                name = str(proj.get("name") or "").strip()
                if not name:
                    continue
                item = QListWidgetItem(name)
                item.setData(Qt.ItemDataRole.UserRole, name)
                tips: List[str] = []
                root_dir = str(proj.get("root_dir") or "").strip()
                if root_dir:
                    tips.append(f"项目目录：{root_dir}")
                updated = str(proj.get("updated_at") or "").strip()
                if updated:
                    tips.append(f"更新时间：{updated}")
                if tips:
                    item.setToolTip("\n".join(tips))
                self.project_list.addItem(item)
                names.append(name)

            self.count_label.setText(f"{len(names)} 个项目")
            if not names:
                self.hint_label.setText(
                    "暂无项目：点击下方「＋ 新建项目」创建，"
                    "创建后会出现在此列表中。"
                )
            else:
                self.hint_label.setText(
                    "双击左侧项目进入工作区；可通过下方按钮新建或删除项目。"
                )
            if select and select in names:
                for i in range(self.project_list.count()):
                    if self.project_list.item(i).data(Qt.ItemDataRole.UserRole) == select:
                        self.project_list.setCurrentRow(i)
                        break
            self._sync_delete_enabled()
        finally:
            self.project_list.blockSignals(False)

    def _sync_delete_enabled(self) -> None:
        item = self.project_list.currentItem()
        self.btn_delete.setEnabled(item is not None and item.isSelected())

    def _on_delete_clicked(self) -> None:
        item = self.project_list.currentItem()
        if item is None or not item.isSelected():
            return
        name = str(item.data(Qt.ItemDataRole.UserRole) or item.text() or "").strip()
        if name:
            self.project_delete_requested.emit(name)

    def _on_item_double_clicked(self, item: QListWidgetItem) -> None:
        name = str(item.data(Qt.ItemDataRole.UserRole) or item.text() or "").strip()
        if name:
            self.project_open_requested.emit(name)
