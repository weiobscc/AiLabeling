"""主窗口内嵌的启动首页：展示软件信息、已有项目、环境准备与新建项目模板。"""
from __future__ import annotations

import sys
from typing import List, Optional

from PyQt6.QtCore import QSize, Qt, QThread, pyqtSignal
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
from frontend.ui.common.fa_icons import fa_icon, icon_pixmap, logo_pixmap
from frontend.ui.theme import (
    DANGER,
    PRIMARY,
    SUCCESS_DARK,
    TEXT,
    TEXT_MUTED,
    TEXT_SECONDARY,
    UI_ICON_DIR,
    set_variant,
)

_CHECK_PNG = (UI_ICON_DIR / "check.png").as_posix()

_STYLE = """
QWidget#startupPage { background: #F6F7FB; }
QFrame#heroCard {
    background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
        stop: 0 #EDF4FF, stop: 0.55 #F7FAFF, stop: 1 #FFFFFF);
    border: 1px solid #DFE8F6;
    border-radius: 18px;
}
QFrame#heroStats {
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid #E3ECFA;
    border-radius: 14px;
}
QFrame#card {
    background: #FFFFFF;
    border: 1px solid #E6EAF2;
    border-radius: 16px;
}
QFrame#softPanel {
    background: #F8FAFC;
    border: 1px solid #EEF2F7;
    border-radius: 10px;
}
QListWidget#projectList, QListWidget#envList {
    background: transparent;
    border: none;
    outline: none;
    font-size: 13px;
    color: #334155;
}
QListWidget#projectList::item, QListWidget#envList::item {
    padding: 8px 10px;
    margin: 2px 0;
    border-radius: 9px;
    color: #334155;
}
QListWidget#projectList::item:hover, QListWidget#envList::item:hover {
    background: #F1F5F9;
}
QListWidget#projectList::item:selected {
    background: #EFF6FF;
    color: #1D4ED8;
}
QListWidget#envList::item:disabled {
    color: #059669;
}
QListWidget#envList::indicator {
    width: 16px;
    height: 16px;
    border: 1.5px solid #CBD5E1;
    border-radius: 5px;
    background: #FFFFFF;
}
QListWidget#envList::indicator:hover {
    border-color: #93C5FD;
}
QListWidget#envList::indicator:checked {
    background: #2563EB;
    border-color: #2563EB;
    image: url(__CHECK_PNG__);
}
""".replace("__CHECK_PNG__", _CHECK_PNG)

_FALLBACK_TEMPLATES = [
    {"id": "blank", "name": "空白项目",
     "description": "仅创建项目目录与默认标签，流程自行搭建。"},
    {"id": "yolo_detect", "name": "YOLO 目标检测",
     "description": "加载图片 → 人工标注 → 导出 YOLO 检测数据集"},
    {"id": "yolo_seg", "name": "YOLO 实例分割",
     "description": "加载图片 → 人工标注（多边形/画笔） → 导出 YOLO 分割数据集"},
    {"id": "yolo_obb", "name": "YOLO 旋转框（OBB）",
     "description": "加载图片 → 人工标注（OBB 旋转框） → 导出 YOLO OBB 数据集"},
    {"id": "yolo_pose", "name": "YOLO 姿态关键点",
     "description": "加载图片 → 人工标注（关键点） → 导出 YOLO Pose 数据集"},
    {"id": "yolo_cls", "name": "YOLO 图像分类",
     "description": "加载图片 → 人工标注（图像分类） → 导出 YOLO Classify 数据集"},
    {"id": "ocr", "name": "OCR 文本标注（PaddleOCR）",
     "description": "加载图片 → OCR 四点文本标注 → 导出 PaddleOCR 数据集"},
]


def _rgba(hex_color: str, alpha: float) -> str:
    c = QColor(hex_color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {alpha})"


def _icon_chip(icon_name: str, color: str, size: int = 36, icon_size: int = 18) -> QLabel:
    chip = QLabel()
    chip.setFixedSize(size, size)
    chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
    chip.setPixmap(icon_pixmap(icon_name, color, icon_size))
    chip.setStyleSheet(
        f"background: {_rgba(color, 0.12)}; border-radius: {size // 4}px;"
    )
    return chip


def _badge(text: str, color: str = PRIMARY, bg: str = "#EFF6FF") -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(
        f"font-size: 11px; font-weight: 600; color: {color};"
        f" background: {bg}; border-radius: 10px; padding: 3px 9px;"
    )
    return label


def _feature_chip(icon_name: str, text: str, color: str) -> QFrame:
    chip = QFrame()
    chip.setStyleSheet(
        "QFrame { background: rgba(255, 255, 255, 0.82);"
        " border: 1px solid #E3ECFA; border-radius: 11px; }"
    )
    lay = QHBoxLayout(chip)
    lay.setContentsMargins(10, 6, 12, 6)
    lay.setSpacing(6)
    icon = QLabel()
    icon.setPixmap(icon_pixmap(icon_name, color, 14))
    lay.addWidget(icon)
    label = QLabel(text)
    label.setStyleSheet("font-size: 12px; font-weight: 500; color: #334155;")
    lay.addWidget(label)
    return chip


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
        self.setObjectName("newProjectDialog")
        self.setWindowTitle("新建项目")
        self.setMinimumWidth(480)
        self.setStyleSheet("QDialog#newProjectDialog { background: #FFFFFF; }")
        root = QVBoxLayout(self)
        root.setContentsMargins(26, 24, 26, 22)
        root.setSpacing(12)

        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(_icon_chip("folder-plus", PRIMARY, 42, 20))
        head_box = QVBoxLayout()
        head_box.setSpacing(2)
        title = QLabel("新建项目")
        title.setStyleSheet(f"font-size: 19px; font-weight: 700; color: {TEXT};")
        head_box.addWidget(title)
        subtitle = QLabel("输入项目名称并选择流程模板，创建后可继续编辑流程")
        subtitle.setStyleSheet(f"font-size: 12px; color: {TEXT_MUTED};")
        head_box.addWidget(subtitle)
        head.addLayout(head_box)
        head.addStretch()
        root.addLayout(head)

        root.addSpacing(4)
        name_label = QLabel("项目名称")
        name_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #475569;")
        root.addWidget(name_label)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("例如 my_det_project")
        root.addWidget(self.name_edit)

        tpl_label = QLabel("项目模板")
        tpl_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #475569;")
        root.addWidget(tpl_label)
        self.template_combo = QComboBox()
        for tpl in (templates or _FALLBACK_TEMPLATES):
            self.template_combo.addItem(tpl.get("name", tpl.get("id", "")), tpl.get("id", ""))
        root.addWidget(self.template_combo)

        desc_panel = QFrame()
        desc_panel.setObjectName("softPanel")
        desc_lay = QHBoxLayout(desc_panel)
        desc_lay.setContentsMargins(12, 10, 12, 10)
        desc_lay.setSpacing(10)
        desc_icon = QLabel()
        desc_icon.setPixmap(icon_pixmap("info", TEXT_MUTED, 15))
        desc_icon.setAlignment(Qt.AlignmentFlag.AlignTop)
        desc_lay.addWidget(desc_icon)
        self.desc_label = QLabel("")
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet(
            "font-size: 12px; color: #475569; background: transparent;"
        )
        desc_lay.addWidget(self.desc_label, 1)
        root.addWidget(desc_panel)
        self._templates = templates or _FALLBACK_TEMPLATES
        self.template_combo.currentIndexChanged.connect(self._update_desc)
        self._update_desc()

        root.addSpacing(4)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        ok_btn.setText("创建")
        cancel_btn.setText("取消")
        ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        set_variant(ok_btn, "primary")
        ok_btn.setDefault(True)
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
    """启动首页：软件信息卡片 + 已有项目 / 环境准备。"""

    project_open_requested = pyqtSignal(str)  # 项目名
    project_create_requested = pyqtSignal()
    project_import_requested = pyqtSignal()
    project_delete_requested = pyqtSignal(str)  # 项目名

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("startupPage")
        self.setStyleSheet(_STYLE)
        self._env_thread: Optional[EnvInstallThread] = None
        self._env_report: List[dict] = []
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 26, 32, 26)
        outer.setSpacing(0)

        content = QWidget()
        content_lay = QVBoxLayout(content)
        content_lay.setContentsMargins(0, 0, 0, 0)
        content_lay.setSpacing(18)
        outer.addWidget(content)

        # ---------- 顶部：品牌 Hero ----------
        info_card = QFrame()
        info_card.setObjectName("heroCard")
        info_lay = QHBoxLayout(info_card)
        info_lay.setContentsMargins(28, 24, 26, 24)
        info_lay.setSpacing(24)

        left = QVBoxLayout()
        left.setSpacing(10)
        brand_row = QHBoxLayout()
        brand_row.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(logo_pixmap(44))
        logo.setFixedSize(48, 48)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo.setStyleSheet(
            "background: #FFFFFF; border: 1px solid #E3ECFA; border-radius: 14px;"
        )
        brand_row.addWidget(logo)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title = QLabel("AI 标注训练软件")
        title.setStyleSheet(
            f"font-size: 26px; font-weight: 800; color: {TEXT}; background: transparent;"
        )
        title_row.addWidget(title)
        title_row.addWidget(_badge("v1.0"))
        title_row.addStretch()
        title_box.addLayout(title_row)
        subtitle = QLabel(
            "通用图片标注 · 传统预处理 · 标准数据集导入导出 · 训练环境一体化平台"
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(
            f"font-size: 13px; color: {TEXT_SECONDARY}; background: transparent;"
        )
        title_box.addWidget(subtitle)
        brand_row.addLayout(title_box, 1)
        left.addLayout(brand_row)

        left.addSpacing(2)
        chips = QHBoxLayout()
        chips.setSpacing(8)
        chips.addWidget(_feature_chip("mouse-pointer-2", "多类型标注", PRIMARY))
        chips.addWidget(_feature_chip("layers", "智能预处理", "#8B5CF6"))
        chips.addWidget(_feature_chip("package", "标准数据集", "#6366F1"))
        chips.addWidget(_feature_chip("rocket", "训练池管理", SUCCESS_DARK))
        chips.addStretch()
        left.addLayout(chips)

        version = QLabel(
            f"FastAPI + PyQt6 + SQLite　·　Python {sys.version.split()[0]}"
        )
        version.setStyleSheet(
            f"font-size: 11px; color: #94A3B8; background: transparent;"
        )
        left.addWidget(version)
        info_lay.addLayout(left, 1)

        stats = QFrame()
        stats.setObjectName("heroStats")
        stats_lay = QVBoxLayout(stats)
        stats_lay.setContentsMargins(16, 14, 16, 14)
        stats_lay.setSpacing(10)
        for icon_name, color, value, caption in (
            ("shapes", PRIMARY, "6 种标注类型", "矩形 / 多边形 / OBB / 关键点 / 分类 / OCR"),
            ("file-output", "#6366F1", "7 种导出格式", "YOLO · COCO · PaddleOCR 数据集互通"),
            ("cpu", SUCCESS_DARK, "6 类隔离环境", "common · ui · cuda(torch) · yolo · paddleocr · models"),
        ):
            row = QHBoxLayout()
            row.setSpacing(10)
            row.addWidget(_icon_chip(icon_name, color, 30, 15))
            box = QVBoxLayout()
            box.setSpacing(0)
            v = QLabel(value)
            v.setStyleSheet(f"font-size: 12px; font-weight: 700; color: {TEXT};")
            box.addWidget(v)
            c = QLabel(caption)
            c.setStyleSheet(f"font-size: 10px; color: {TEXT_MUTED};")
            box.addWidget(c)
            row.addLayout(box, 1)
            stats_lay.addLayout(row)
        stats.setMinimumWidth(268)
        info_lay.addWidget(stats, 0)
        content_lay.addWidget(info_card)

        # ---------- 下方：项目（左）/ 环境（右） ----------
        bottom = QWidget()
        bottom_lay = QHBoxLayout(bottom)
        bottom_lay.setContentsMargins(0, 0, 0, 0)
        bottom_lay.setSpacing(18)

        # 左：已有项目
        project_card = QFrame()
        project_card.setObjectName("card")
        project_lay = QVBoxLayout(project_card)
        project_lay.setContentsMargins(18, 16, 18, 18)
        project_lay.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(_icon_chip("folder-open", PRIMARY, 34, 17))
        head_box = QVBoxLayout()
        head_box.setSpacing(0)
        head_title = QLabel("已有项目")
        head_title.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {TEXT};")
        head_box.addWidget(head_title)
        head_sub = QLabel("双击项目进入工作区")
        head_sub.setStyleSheet(f"font-size: 11px; color: {TEXT_MUTED};")
        head_box.addWidget(head_sub)
        head.addLayout(head_box)
        head.addStretch()
        self.count_label = QLabel("0 个项目")
        self.count_label.setStyleSheet(
            "font-size: 11px; font-weight: 600; color: #475569;"
            " background: #F1F5F9; border-radius: 10px; padding: 3px 9px;"
        )
        head.addWidget(self.count_label)
        project_lay.addLayout(head)

        self.hint_label = QLabel("")
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(
            "font-size: 12px; color: #64748B; background: #F8FAFC;"
            " border: 1px solid #EEF2F7; border-radius: 10px; padding: 9px 11px;"
        )
        project_lay.addWidget(self.hint_label)

        self.project_list = QListWidget()
        self.project_list.setObjectName("projectList")
        self.project_list.setToolTip("双击项目进入工作区")
        self.project_list.setSelectionMode(
            QListWidget.SelectionMode.SingleSelection
        )
        self.project_list.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.project_list.itemSelectionChanged.connect(self._sync_delete_enabled)
        project_lay.addWidget(self.project_list, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.btn_new = QPushButton("新建项目")
        self.btn_new.setIcon(
            fa_icon(
                "plus",
                normal="#FFFFFF",
                active="#FFFFFF",
                on="#FFFFFF",
                disabled="#FFFFFF",
                size=15,
            )
        )
        self.btn_new.setProperty("variant", "primary")
        self.btn_new.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_new.clicked.connect(self.project_create_requested.emit)
        btn_row.addWidget(self.btn_new, 1)
        self.btn_import = QPushButton("导入项目")
        self.btn_import.setIcon(
            fa_icon(
                "import",
                normal="#475569",
                active="#2563EB",
                on="#2563EB",
                disabled="#CBD5E1",
                size=15,
            )
        )
        self.btn_import.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_import.setToolTip(
            "导入其他电脑发来的项目文件夹或压缩包（.zip），继续未完成的标注"
        )
        self.btn_import.clicked.connect(self.project_import_requested.emit)
        btn_row.addWidget(self.btn_import, 1)
        self.btn_delete = QPushButton("删除项目")
        self.btn_delete.setIcon(
            fa_icon(
                "trash",
                normal="#DC2626",
                active="#B91C1C",
                on="#B91C1C",
                disabled="#CBD5E1",
                size=15,
            )
        )
        self.btn_delete.setProperty("variant", "danger")
        self.btn_delete.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete.setToolTip("删除左侧选中的项目")
        self.btn_delete.setEnabled(False)
        self.btn_delete.clicked.connect(self._on_delete_clicked)
        btn_row.addWidget(self.btn_delete, 1)
        project_lay.addLayout(btn_row)

        # 右：环境准备
        env_card = QFrame()
        env_card.setObjectName("card")
        env_lay = QVBoxLayout(env_card)
        env_lay.setContentsMargins(18, 16, 18, 18)
        env_lay.setSpacing(10)

        env_head = QHBoxLayout()
        env_head.setSpacing(10)
        env_head.addWidget(_icon_chip("cpu", SUCCESS_DARK, 34, 17))
        env_box = QVBoxLayout()
        env_box.setSpacing(0)
        env_title = QLabel("环境准备")
        env_title.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {TEXT};")
        env_box.addWidget(env_title)
        env_sub = QLabel("isolated runtime · 检查与安装依赖")
        env_sub.setStyleSheet(f"font-size: 11px; color: {TEXT_MUTED};")
        env_box.addWidget(env_sub)
        env_head.addLayout(env_box)
        env_head.addStretch()
        self.env_summary_label = QLabel("")
        self.env_summary_label.setStyleSheet(
            "font-size: 11px; color: #64748B; background: transparent;"
        )
        env_head.addWidget(self.env_summary_label)
        env_lay.addLayout(env_head)

        env_tip = QLabel(
            "基于 envmanger 管理各环境独立 site-packages；勾选缺少依赖的环境后点击"
            "「一键安装缺失依赖」。cuda 环境作为共享 Torch 运行时，会自动检测 NVIDIA 显卡："
            "有显卡装 GPU 版、无显卡装 CPU 版，yolo 等工具环境自动复用（默认不勾选，安装工具环境时会自动补齐）；"
            "模型权重可通过「模型下载」从魔搭 ModelScope / HuggingFace 一键获取到 backend/model_zoo/。"
        )
        env_tip.setWordWrap(True)
        env_tip.setStyleSheet(
            "font-size: 12px; color: #64748B; background: #F8FAFC;"
            " border: 1px solid #EEF2F7; border-radius: 10px; padding: 9px 11px;"
        )
        env_lay.addWidget(env_tip)

        self.env_list = QListWidget()
        self.env_list.setObjectName("envList")
        self.env_list.setToolTip("缺少依赖的环境可勾选后一键安装")
        env_lay.addWidget(self.env_list, 1)

        env_actions = QHBoxLayout()
        env_actions.setSpacing(10)
        self.btn_env_refresh = QPushButton("重新检查")
        self.btn_env_refresh.setIcon(
            fa_icon("refresh-cw", normal="#475569", active="#0F172A", size=14)
        )
        self.btn_env_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_env_refresh.clicked.connect(self.refresh_env_status)
        env_actions.addWidget(self.btn_env_refresh)
        self.btn_env_install = QPushButton("一键安装缺失依赖")
        self.btn_env_install.setIcon(
            fa_icon(
                "download",
                normal="#FFFFFF",
                active="#FFFFFF",
                on="#FFFFFF",
                disabled="#FFFFFF",
                size=14,
            )
        )
        self.btn_env_install.setProperty("variant", "primary")
        self.btn_env_install.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_env_install.clicked.connect(self._on_env_install)
        env_actions.addWidget(self.btn_env_install)
        self.btn_model_download = QPushButton("模型下载")
        self.btn_model_download.setIcon(
            fa_icon("package", normal="#475569", active="#2563EB", size=14)
        )
        self.btn_model_download.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_model_download.setToolTip(
            "从魔搭 ModelScope / HuggingFace 一键下载模型权重到 backend/model_zoo/"
        )
        self.btn_model_download.clicked.connect(self._open_model_download)
        env_actions.addWidget(self.btn_model_download)
        env_actions.addStretch()
        env_lay.addLayout(env_actions)

        self.env_status_label = QLabel("")
        self.env_status_label.setWordWrap(True)
        self.env_status_label.setStyleSheet(
            "font-size: 11px; color: #94A3B8; background: transparent;"
        )
        env_lay.addWidget(self.env_status_label)

        bottom_lay.addWidget(project_card, 5)
        bottom_lay.addWidget(env_card, 7)
        content_lay.addWidget(bottom, 1)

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
                item.setIcon(
                    fa_icon(
                        "folder",
                        normal="#94A3B8",
                        active="#2563EB",
                        on="#2563EB",
                        size=17,
                    )
                )
                item.setSizeHint(QSize(0, 46))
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
                    "暂无项目：点击下方「新建项目」创建，或通过「导入项目」导入其他电脑发来的项目文件夹/压缩包。"
                )
            else:
                self.hint_label.setText(
                    "双击左侧项目进入工作区；可通过下方按钮新建、导入或删除项目。"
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
    # 环境检查 / 一键安装 / 模型下载
    # ------------------------------------------------------------------ #
    def _open_model_download(self) -> None:
        from frontend.ui.common.model_download_dialog import ModelDownloadDialog

        dlg = ModelDownloadDialog(self)
        dlg.exec()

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
            if info.get("variant") and name == "cuda":
                text += f"（{'GPU' if info.get('variant') == 'gpu' else 'CPU'} 版）"
            if ok:
                ok_count += 1
                text += "　✓ 已就绪"
            else:
                missing_envs += 1
                preview = "、".join(missing[:3]) + ("…" if len(missing) > 3 else "")
                text += f"　缺少 {len(missing)} 项：{preview}"
            li = QListWidgetItem(text)
            li.setData(Qt.ItemDataRole.UserRole, name)
            li.setSizeHint(QSize(0, 40))
            li.setIcon(
                fa_icon(
                    "circle-check" if ok else "circle-exclamation-point",
                    normal="#059669" if ok else "#D97706",
                    active="#059669" if ok else "#D97706",
                    on="#059669" if ok else "#D97706",
                    disabled="#059669" if ok else "#D97706",
                    size=16,
                )
            )
            tip_lines = [
                str(info.get("description") or ""),
                f"安装目录：{info.get('site_packages', '')}",
            ]
            if missing:
                tip_lines.append("缺少依赖：" + ", ".join(missing))
            li.setToolTip("\n".join(x for x in tip_lines if x))
            if ok:
                li.setForeground(QColor("#059669"))
                li.setFlags(li.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            else:
                li.setForeground(QColor(TEXT_SECONDARY))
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
                "font-size: 11px; font-weight: 600; color: #059669;"
                " background: #ECFDF5; border-radius: 10px; padding: 3px 9px;"
            )
        else:
            self.env_summary_label.setText(
                f"已就绪 {ok_count}/{total} · {missing_envs} 个缺少依赖"
            )
            self.env_summary_label.setStyleSheet(
                "font-size: 11px; font-weight: 600; color: #D97706;"
                " background: #FFFBEB; border-radius: 10px; padding: 3px 9px;"
            )

    def refresh_env_status(self) -> None:
        if self._env_thread is not None and self._env_thread.isRunning():
            return
        try:
            report = environment_report()
        except Exception as exc:  # noqa: BLE001
            report = []
            self.env_status_label.setText(f"环境检查失败：{exc}")
            self.env_status_label.setStyleSheet(
                f"font-size: 11px; color: {DANGER}; background: transparent;"
            )
        self._populate_env_list(report)
        if report:
            self.env_status_label.setText(
                f"Python {sys.version.split()[0]} · envmanger 独立 site-packages 检查完成"
            )
            self.env_status_label.setStyleSheet(
                "font-size: 11px; color: #94A3B8; background: transparent;"
            )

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
            self.env_status_label.setStyleSheet(
                "font-size: 11px; color: #D97706; background: transparent;"
            )
            return
        self.btn_env_install.setEnabled(False)
        self.btn_env_refresh.setEnabled(False)
        self.env_status_label.setText("正在安装：" + "、".join(targets) + " …")
        self.env_status_label.setStyleSheet(
            "font-size: 11px; color: #2563EB; background: transparent;"
        )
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
        self.env_status_label.setStyleSheet(
            "font-size: 11px; color: #059669; background: transparent;"
        )

    def _on_env_install_failed(self, message: str) -> None:
        self._finish_env_thread()
        self.refresh_env_status()
        self.env_status_label.setText(f"安装失败：{message}")
        self.env_status_label.setStyleSheet(
            "font-size: 11px; color: #DC2626; background: transparent;"
        )
