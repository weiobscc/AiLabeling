"""训练工具页 —— 选择/构建训练数据集并加入训练池（任务队列）。"""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client
from frontend.ui.common.fa_icons import fa_icon, icon_pixmap
from frontend.ui.common.schema_form import SchemaFormWidget

_PRIMARY = """
QPushButton { background: #2563EB; color: #FFFFFF; border: none; border-radius: 9px;
  padding: 7px 18px; font-size: 13px; font-weight: 600; }
QPushButton:hover { background: #1D4ED8; }
QPushButton:pressed { background: #1E40AF; }
QPushButton:disabled { background: #BFDBFE; color: #FFFFFF; }
"""

_BTN = """
QPushButton { background: #FFFFFF; border: 1px solid #D5DDE9; border-radius: 8px;
  padding: 5px 12px; font-size: 12px; color: #334155; }
QPushButton:hover { background: #F8FAFC; border-color: #C3CEDF; color: #0F172A; }
QPushButton:pressed { background: #F1F5F9; }
QPushButton:disabled { color: #B6C2D2; background: #F8FAFC; border-color: #E9EEF5; }
"""

_DANGER = """
QPushButton { background: #FFFFFF; color: #B91C1C; border: 1px solid #FECACA;
  border-radius: 8px; padding: 5px 12px; font-size: 12px; }
QPushButton:hover { background: #FEF2F2; border-color: #FCA5A5; }
"""

_FIELD_LBL = "font-size: 12px; color: #475569;"
_CARD_STYLE = (
    "QFrame#trainCard { background: #FFFFFF; border: 1px solid #E6EAF2;"
    " border-radius: 12px; }"
)


class TrainPage(QWidget):
    """训练池页面：数据集选择 + 训练参数 + 任务队列。"""

    def __init__(self, ws, parent=None) -> None:
        super().__init__(parent)
        self.ws = ws
        self.session = ws.session
        self._node_id = ""
        self._tool_id = "train_yolo"
        self._meta: dict = {}
        self._form: Optional[SchemaFormWidget] = None
        self._build_ui()
        self._timer = QTimer(self)
        self._timer.setInterval(1500)
        self._timer.timeout.connect(self.refresh_jobs)

    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        # 标题区
        head = QHBoxLayout()
        head.setSpacing(10)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(icon_pixmap("rocket", color="#2563EB", size=22))
        icon_lbl.setFixedSize(38, 38)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet(
            "background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 10px;"
        )
        head.addWidget(icon_lbl)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.title = QLabel("训练工具")
        self.title.setStyleSheet("font-size: 17px; font-weight: 700; color: #0F172A;")
        title_box.addWidget(self.title)
        subtitle = QLabel("选择标注数据集并配置超参数，加入训练池后由后端顺序执行")
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("font-size: 12px; color: #64748B;")
        title_box.addWidget(subtitle)
        head.addLayout(title_box, 1)
        root.addLayout(head)

        self.desc_label = QLabel("选择标注数据集，配置超参数后加入训练池；任务由后端顺序执行。")
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet(
            "font-size: 12px; color: #475569; background: #EFF6FF;"
            " border: 1px solid #BFDBFE; border-radius: 10px; padding: 10px;"
        )
        root.addWidget(self.desc_label)

        # 数据集选择卡片
        ds_card = QFrame()
        ds_card.setObjectName("trainCard")
        ds_card.setStyleSheet(_CARD_STYLE)
        ds_layout = QVBoxLayout(ds_card)
        ds_layout.setContentsMargins(14, 12, 14, 12)
        ds_layout.setSpacing(8)
        ds_row = QHBoxLayout()
        ds_row.setSpacing(8)
        lbl_ds = QLabel("训练数据集：")
        lbl_ds.setStyleSheet(_FIELD_LBL)
        ds_row.addWidget(lbl_ds)
        self.dataset_combo = QComboBox()
        self.dataset_combo.setMinimumWidth(320)
        ds_row.addWidget(self.dataset_combo, 1)
        self.btn_refresh_ds = QPushButton("刷新数据集")
        self.btn_refresh_ds.setStyleSheet(_BTN)
        self.btn_refresh_ds.setIcon(fa_icon("refresh-cw", size=14))
        self.btn_refresh_ds.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_ds.clicked.connect(self.refresh_datasets)
        ds_row.addWidget(self.btn_refresh_ds)
        self.btn_browse_ds = QPushButton("选择文件夹…")
        self.btn_browse_ds.setStyleSheet(_BTN)
        self.btn_browse_ds.setIcon(fa_icon("folder-open", size=14))
        self.btn_browse_ds.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_browse_ds.clicked.connect(self._browse_dataset)
        ds_row.addWidget(self.btn_browse_ds)
        ds_layout.addLayout(ds_row)
        root.addWidget(ds_card)

        # 训练参数卡片
        form_card = QFrame()
        form_card.setObjectName("trainCard")
        form_card.setStyleSheet(_CARD_STYLE)
        form_card_lay = QVBoxLayout(form_card)
        form_card_lay.setContentsMargins(14, 12, 14, 12)
        form_card_lay.setSpacing(6)
        head_row = QHBoxLayout()
        head_row.setSpacing(6)
        head_icon = QLabel()
        head_icon.setPixmap(icon_pixmap("sliders-horizontal", color="#64748B", size=14))
        head_row.addWidget(head_icon)
        head_title = QLabel("训练参数")
        head_title.setStyleSheet("font-size: 12px; font-weight: 700; color: #334155;")
        head_row.addWidget(head_title)
        head_row.addStretch()
        form_card_lay.addLayout(head_row)
        self.form_host = QWidget()
        self.form_lay = QVBoxLayout(self.form_host)
        self.form_lay.setContentsMargins(0, 0, 0, 0)
        self.form_lay.setSpacing(6)
        form_card_lay.addWidget(self.form_host)
        root.addWidget(form_card)

        # 任务名称 + 加入
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        lbl_name = QLabel("任务名称：")
        lbl_name.setStyleSheet(_FIELD_LBL)
        act_row.addWidget(lbl_name)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("留空自动命名")
        act_row.addWidget(self.name_edit, 1)
        self.btn_enqueue = QPushButton("加入训练池")
        self.btn_enqueue.setStyleSheet(_PRIMARY)
        self.btn_enqueue.setIcon(
            fa_icon("plus", normal="#FFFFFF", active="#FFFFFF", on="#FFFFFF", size=15)
        )
        self.btn_enqueue.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_enqueue.clicked.connect(self.enqueue_job)
        act_row.addWidget(self.btn_enqueue)
        root.addLayout(act_row)

        # 训练队列
        jobs_head = QHBoxLayout()
        jobs_head.setSpacing(8)
        jobs_icon = QLabel()
        jobs_icon.setPixmap(icon_pixmap("list-checks", color="#64748B", size=15))
        jobs_head.addWidget(jobs_icon)
        head = QLabel("训练池 / 任务队列")
        head.setStyleSheet("font-size: 13px; font-weight: 700; color: #0F172A;")
        jobs_head.addWidget(head)
        jobs_head.addStretch()
        self.btn_refresh_jobs = QPushButton("刷新")
        self.btn_refresh_jobs.setStyleSheet(_BTN)
        self.btn_refresh_jobs.setIcon(fa_icon("refresh-cw", size=14))
        self.btn_refresh_jobs.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_jobs.clicked.connect(self.refresh_jobs)
        jobs_head.addWidget(self.btn_refresh_jobs)
        self.btn_cancel = QPushButton("取消选中任务")
        self.btn_cancel.setStyleSheet(_DANGER)
        self.btn_cancel.setIcon(fa_icon("circle-x", normal="#DC2626", active="#B91C1C", size=14))
        self.btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel.clicked.connect(self._cancel_selected)
        jobs_head.addWidget(self.btn_cancel)
        root.addLayout(jobs_head)

        self.jobs_table = QTableWidget(0, 7)
        self.jobs_table.setHorizontalHeaderLabels(
            ["ID", "名称", "类型", "数据集", "状态", "进度", "信息"]
        )
        self.jobs_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.jobs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.jobs_table.setAlternatingRowColors(True)
        self.jobs_table.verticalHeader().setVisible(False)
        self.jobs_table.horizontalHeader().setStretchLastSection(True)
        self.jobs_table.setShowGrid(False)
        root.addWidget(self.jobs_table, 1)

    # ------------------------------------------------------------------ #
    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        self._meta = meta
        self.title.setText(f"训练工具 · {meta.get('name', tool_id)}")
        self.desc_label.setText(meta.get("description", ""))
        if self._form is not None:
            self._form.setParent(None)
            self._form.deleteLater()
        self._form = SchemaFormWidget(meta.get("params", []), params, self.form_host)
        self._form.params_changed.connect(
            lambda values: self.ws.update_active_node_params(values)
        )
        self.form_lay.addWidget(self._form)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()
        self._timer.start()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def refresh(self) -> None:
        self.refresh_datasets()
        self.refresh_jobs()

    def refresh_datasets(self) -> None:
        if not self.session.project_id:
            return
        current = self.dataset_combo.currentData()
        try:
            datasets = get_api_client().list_datasets(self.session.project_id)
        except Exception:  # noqa: BLE001
            datasets = []
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        for ds in datasets:
            label = f"{ds.get('name')} [{ds.get('task_type') or '?'}] · {ds.get('images', 0)} 图"
            self.dataset_combo.addItem(label, ds.get("path", ""))
        # 保留手动选择的外部路径
        if current and self.dataset_combo.findData(current) < 0:
            self.dataset_combo.addItem(f"[外部] {current}", current)
            self.dataset_combo.setCurrentIndex(self.dataset_combo.count() - 1)
        elif current:
            idx = self.dataset_combo.findData(current)
            if idx >= 0:
                self.dataset_combo.setCurrentIndex(idx)
        self.dataset_combo.blockSignals(False)

    def _browse_dataset(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择训练数据集目录")
        if not folder:
            return
        self.dataset_combo.addItem(f"[外部] {folder}", folder)
        self.dataset_combo.setCurrentIndex(self.dataset_combo.count() - 1)

    def refresh_jobs(self) -> None:
        if not self.session.project_id:
            return
        try:
            jobs = get_api_client().list_jobs(self.session.project_id)
        except Exception:  # noqa: BLE001
            jobs = []
        self.jobs_table.setRowCount(len(jobs))
        for row, job in enumerate(jobs):
            values = [
                str(job.get("id", "")),
                job.get("name", ""),
                job.get("job_type", ""),
                job.get("dataset_path", ""),
                job.get("status", ""),
                f"{int(round(float(job.get('progress', 0.0)) * 100))}%",
                job.get("message", ""),
            ]
            for col, val in enumerate(values):
                item = QTableWidgetItem(str(val))
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, job.get("id"))
                self.jobs_table.setItem(row, col, item)
        self.jobs_table.resizeColumnsToContents()

    def enqueue_job(self) -> None:
        if not self.session.project_id:
            self.ws.message("请先选择或创建项目", 2500)
            return
        dataset_path = self.dataset_combo.currentData() or ""
        if not dataset_path:
            self.ws.message("请先选择训练数据集（可先通过导出工具生成）", 3000)
            return
        params = self._form.values() if self._form is not None else {}
        self.ws.update_active_node_params(params)
        try:
            job = get_api_client().create_job(
                self.session.project_id,
                self._tool_id,
                dataset_path,
                params=params,
                name=self.name_edit.text().strip(),
            )
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"加入训练池失败：{exc}", 4000)
            return
        self.name_edit.clear()
        self.refresh_jobs()
        self.ws.message(f"已加入训练池：{job.get('name', '')} (#{job.get('id')})", 3000)

    def _cancel_selected(self) -> None:
        row = self.jobs_table.currentRow()
        if row < 0:
            self.ws.message("请先在列表中选择任务", 2000)
            return
        item = self.jobs_table.item(row, 0)
        job_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        if job_id is None:
            return
        try:
            get_api_client().cancel_job(int(job_id))
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"取消失败：{exc}", 3000)
            return
        self.refresh_jobs()
        self.ws.message("任务已取消", 2000)
