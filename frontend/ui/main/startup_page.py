"""主窗口内嵌的启动首页：展示软件信息、已有项目、环境准备与新建项目模板。"""
from __future__ import annotations

import sys
from typing import List, Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from envmanger.envmanger import environment_report, install_requirements
from frontend.project_manager import is_valid_name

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
QListWidget#projectList, QListWidget#envList {
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    background: #FFFFFF;
    font-size: 13px;
    outline: none;
}
QListWidget#projectList::item, QListWidget#envList::item {
    padding: 8px 10px;
    border-radius: 6px;
}
QListWidget#projectList::item:hover, QListWidget#envList::item:hover {
    background: #F1F5F9;
}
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
QPushButton#envPlainBtn {
    background: #FFFFFF;
    color: #334155;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#envPlainBtn:hover { background: #F1F5F9; }
QPushButton#envPlainBtn:disabled { color: #CBD5E1; }
QPushButton#envInstallBtn {
    background: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#envInstallBtn:hover { background: #1D4ED8; }
QPushButton#envInstallBtn:disabled { background: #CBD5E1; color: #F8FAFC; }
"""

_FALLBACK_TEMPLATES = [
    {"id": "blank", "name": "空白项目",
     "description": "仅创建项目目录与默认标签，流程自行搭建。"},
    {"id": "yolo_detect", "name": "YOLO 目标检测",
     "description": "加载图片 → 矩形/多工具标注 → 导出 YOLO 检测数据集"},
    {"id": "yolo_seg", "name": "YOLO 实例分割",
     "description": "加载图片 → 多边形标注 → 导出 YOLO 分割数据集"},
    {"id": "yolo_obb", "name": "YOLO 旋转框（OBB）",
     "description": "加载图片 → 标注页 OBB 旋转框 → 导出 YOLO OBB 数据集"},
    {"id": "yolo_pose", "name": "YOLO 姿态关键点",
     "description": "加载图片 → 关键点标注 → 导出 YOLO Pose 数据集"},
    {"id": "yolo_cls", "name": "YOLO 图像分类",
     "description": "加载图片 → 分类标注 → 导出 YOLO Classify 数据集"},
    {"id": "ocr", "name": "OCR 文本标注（PaddleOCR）",
     "description": "加载图片 → OCR 四点文本标注 → 导出 PaddleOCR 数据集"},
]


class EnvInstallThread(QThread):
    """后台安装缺失环境依赖，避免阻塞界面。"""

    finished_report = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, env_names: List[str], parent=None) -> None:
        super().__init__(parent)
        self._names = list(env_names)

    def run(self) -> None:
        try:
            install_requirements(self._names, quiet=True)
            self.finished_report.emit(environment_report())
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class NewProjectDialog(QDialog):
    """新建项目：输入名称并选择项目/流程模板。"""

    def __init__(self, templates: Optional[List[dict]] = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("新建项目")
        self.setMinimumWidth(460)
        self.setStyleSheet("QDialog { background: #FFFFFF; }")
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(10)

        title = QLabel("新建项目")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #0F172A;")
        root.addWidget(title)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(QLabel("项目名称："))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("例如 my_det_project")
        row.addWidget(self.name_edit, 1)
        root.addLayout(row)

        tpl_row = QHBoxLayout()
        tpl_row.setSpacing(8)
        tpl_row.addWidget(QLabel("项目模板："))
        self.template_combo = QComboBox()
        for tpl in (templates or _FALLBACK_TEMPLATES):
            self.template_combo.addItem(tpl.get("name", tpl.get("id", "")), tpl.get("id", ""))
        tpl_row.addWidget(self.template_combo, 1)
        root.addLayout(tpl_row)

        self.desc_label = QLabel("")
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet(
            "font-size: 12px; color: #475569; background: #F8FAFC;"
            " border: 1px solid #E2E8F0; border-radius: 6px; padding: 8px;"
        )
        root.addWidget(self.desc_label)
        self._templates = templates or _FALLBACK_TEMPLATES
        self.template_combo.currentIndexChanged.connect(self._update_desc)
        self._update_desc()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("创建")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _update_desc(self, *_args) -> None:
        idx = self.template_combo.currentIndex()
        tpl = self._templates[idx] if 0 <= idx < len(self._templates) else {}
        self.desc_label.setText(tpl.get("description", ""))

    def _on_accept(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "请输入项目名称。")
            return
        if not is_valid_name(name):
            QMessageBox.warning(
                self, "提示", "项目名称不能包含 \\ / : * ? \" < > | 等字符。"
            )
            return
        self.accept()

    def project_name(self) -> str:
        return self.name_edit.text().strip()

    def template_id(self) -> str:
        return str(self.template_combo.currentData() or "")


class StartupPage(QWidget):
    """启动首页：上方软件信息（3），下方左项目列表（3）/ 右环境准备（7）（7）。"""

    project_open_requested = pyqtSignal(str)  # 项目名
    project_create_requested = pyqtSignal()
    project_delete_requested = pyqtSignal(str)  # 项目名

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("startupPage")
        self.setStyleSheet(_STYLE)
        self._env_thread: Optional[EnvInstallThread] = None
        self._env_report: List[dict] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        # 第一层：软件信息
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
            "矩形 / 多边形 / OBB / 关键点 / 分类 / OCR 文本标注　·　"
            "YOLO / COCO / PaddleOCR 数据集互通　·　训练池与训练环境管理"
        )
        features.setWordWrap(True)
        features.setStyleSheet(
            "font-size: 12px; color: rgba(255, 255, 255, 0.78); background: transparent;"
        )
        info_lay.addWidget(features)
        info_lay.addStretch()

        version = QLabel(
            f"v1.0 · FastAPI + PyQt6 + SQLite · Python {sys.version.split()[0]}"
        )
        version.setStyleSheet(
            "font-size: 11px; color: rgba(255, 255, 255, 0.65); background: transparent;"
        )
        info_lay.addWidget(version)

        # 第二层：左右 3 : 7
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

        # 右（7）：环境准备（envmanger 检查 + 一键安装）
        env_card = QFrame()
        env_card.setObjectName("card")
        env_lay = QVBoxLayout(env_card)
        env_lay.setContentsMargins(18, 14, 18, 16)
        env_lay.setSpacing(8)

        env_head = QHBoxLayout()
        env_head.setSpacing(8)
        env_title = QLabel("环境准备")
        env_title.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #0F172A; background: transparent;"
        )
        env_head.addWidget(env_title)
        env_head.addStretch()
        self.env_summary_label = QLabel("")
        self.env_summary_label.setStyleSheet(
            "font-size: 12px; color: #64748B; background: transparent;"
        )
        env_head.addWidget(self.env_summary_label)
        env_lay.addLayout(env_head)

        env_tip = QLabel(
            "基于 envmanger 管理各环境独立 site-packages；勾选缺少依赖的环境后点击"
            "「一键安装缺失依赖」，CUDA 环境默认不勾选（体积较大，可按需安装）。"
        )
        env_tip.setWordWrap(True)
        env_tip.setStyleSheet("font-size: 12px; color: #64748B;")
        env_lay.addWidget(env_tip)

        self.env_list = QListWidget()
        self.env_list.setObjectName("envList")
        self.env_list.setToolTip("缺少依赖的环境可勾选后一键安装")
        env_lay.addWidget(self.env_list, 1)

        env_actions = QHBoxLayout()
        env_actions.setSpacing(8)
        self.btn_env_refresh = QPushButton("重新检查")
        self.btn_env_refresh.setObjectName("envPlainBtn")
        self.btn_env_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_env_refresh.clicked.connect(self.refresh_env_status)
        env_actions.addWidget(self.btn_env_refresh)
        self.btn_env_install = QPushButton("一键安装缺失依赖")
        self.btn_env_install.setObjectName("envInstallBtn")
        self.btn_env_install.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_env_install.clicked.connect(self._on_env_install)
        env_actions.addWidget(self.btn_env_install)
        env_actions.addStretch()
        env_lay.addLayout(env_actions)

        self.env_status_label = QLabel("")
        self.env_status_label.setWordWrap(True)
        self.env_status_label.setStyleSheet("font-size: 11px; color: #94A3B8;")
        env_lay.addWidget(self.env_status_label)

        bottom_lay.addWidget(project_card, 3)
        bottom_lay.addWidget(env_card, 7)

        root.addWidget(info_card, 3)
        root.addWidget(bottom, 7)

        self.refresh_env_status()

    # ------------------------------------------------------------------ #
    # 项目列表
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

    # ------------------------------------------------------------------ #
    # 环境检查 / 一键安装
    # ------------------------------------------------------------------ #
    def _populate_env_list(self, report: List[dict]) -> None:
        self._env_report = report
        self.env_list.clear()
        ok_count = 0
        missing_envs = 0
        for info in report:
            name = info["name"]
            missing = list(info.get("missing") or [])
            ok = bool(info.get("ok"))
            text = f"{name} · {info.get('label', name)}"
            if ok:
                ok_count += 1
                text += "　✓ 已就绪"
            else:
                missing_envs += 1
                preview = "、".join(missing[:3]) + ("…" if len(missing) > 3 else "")
                text += f"　缺少 {len(missing)} 项：{preview}"
            li = QListWidgetItem(text)
            li.setData(Qt.ItemDataRole.UserRole, name)
            tip_lines = [
                str(info.get("description") or ""),
                f"安装目录：{info.get('site_packages', '')}",
            ]
            if missing:
                tip_lines.append("缺少依赖：" + ", ".join(missing))
            li.setToolTip("\n".join(x for x in tip_lines if x))
            if ok:
                li.setForeground(QColor("#059669"))
            else:
                li.setFlags(li.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                li.setCheckState(
                    Qt.CheckState.Unchecked
                    if name == "cuda"
                    else Qt.CheckState.Checked
                )
            self.env_list.addItem(li)

        total = len(report)
        if missing_envs == 0:
            self.env_summary_label.setText(f"{ok_count}/{total} 全部就绪")
            self.env_summary_label.setStyleSheet(
                "font-size: 12px; color: #059669; font-weight: 600;"
                " background: transparent;"
            )
        else:
            self.env_summary_label.setText(
                f"已就绪 {ok_count}/{total} · {missing_envs} 个环境缺少依赖"
            )
            self.env_summary_label.setStyleSheet(
                "font-size: 12px; color: #D97706; font-weight: 600;"
                " background: transparent;"
            )

    def refresh_env_status(self) -> None:
        if self._env_thread is not None and self._env_thread.isRunning():
            return
        try:
            report = environment_report()
        except Exception as exc:  # noqa: BLE001
            report = []
            self.env_status_label.setText(f"环境检查失败：{exc}")
            self.env_status_label.setStyleSheet("font-size: 11px; color: #DC2626;")
        self._populate_env_list(report)
        if report:
            self.env_status_label.setText(
                f"Python {sys.version.split()[0]} · envmanger 独立 site-packages 检查完成"
            )
            self.env_status_label.setStyleSheet("font-size: 11px; color: #94A3B8;")

    def _on_env_install(self) -> None:
        if self._env_thread is not None and self._env_thread.isRunning():
            return
        targets: List[str] = []
        for i in range(self.env_list.count()):
            item = self.env_list.item(i)
            if not (item.flags() & Qt.ItemFlag.ItemIsUserCheckable):
                continue
            if item.checkState() == Qt.CheckState.Checked:
                targets.append(str(item.data(Qt.ItemDataRole.UserRole) or ""))
        targets = [t for t in targets if t]
        if not targets:
            self.env_status_label.setText("没有勾选需要安装的环境")
            self.env_status_label.setStyleSheet("font-size: 11px; color: #D97706;")
            return
        self.btn_env_install.setEnabled(False)
        self.btn_env_refresh.setEnabled(False)
        self.env_status_label.setText("正在安装：" + "、".join(targets) + " …")
        self.env_status_label.setStyleSheet("font-size: 11px; color: #2563EB;")
        thread = EnvInstallThread(targets, self)
        thread.finished_report.connect(self._on_env_install_done)
        thread.failed.connect(self._on_env_install_failed)
        thread.finished.connect(thread.deleteLater)
        self._env_thread = thread
        thread.start()

    def _finish_env_thread(self) -> None:
        self._env_thread = None
        self.btn_env_install.setEnabled(True)
        self.btn_env_refresh.setEnabled(True)

    def _on_env_install_done(self, report) -> None:
        self._finish_env_thread()
        self._populate_env_list(list(report or []))
        self.env_status_label.setText("依赖安装完成，已重新检查环境。")
        self.env_status_label.setStyleSheet("font-size: 11px; color: #059669;")

    def _on_env_install_failed(self, message: str) -> None:
        self._finish_env_thread()
        self.refresh_env_status()
        self.env_status_label.setText(f"安装失败：{message}")
        self.env_status_label.setStyleSheet("font-size: 11px; color: #DC2626;")
