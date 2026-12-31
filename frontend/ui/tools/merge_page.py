"""数据集合并页 —— 把多份同类型导出的标准数据集合并为一个数据集。"""
from __future__ import annotations

import os

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client
from frontend.ui.common.fa_icons import fa_icon, icon_pixmap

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

_FIELD_LBL = "font-size: 12px; color: #475569;"
_CARD_STYLE = (
    "QFrame#mergeCard { background: #FFFFFF; border: 1px solid #E6EAF2;"
    " border-radius: 12px; }"
)
_STOP_BTN = """
QPushButton { background: #FFFFFF; color: #B91C1C; border: 1px solid #FECACA;
  border-radius: 8px; padding: 5px 12px; font-size: 12px; }
QPushButton:hover { background: #FEF2F2; border-color: #FCA5A5; }
QPushButton:disabled { color: #E2E8F0; border-color: #F1F5F9; background: #FFFFFF; }
"""


class MergePage(QWidget):
    """数据集合并工作区：选择多个数据集目录，后台合并并展示结果。"""

    def __init__(self, ws) -> None:
        super().__init__()
        self.ws = ws
        self.session = ws.session
        self._node_id = ""
        self._tool_id = "merge_dataset"
        self._meta: dict = {}
        self._loading = False
        self._last_output_dir = ""
        self._task_id = None
        self._task_timer = QTimer(self)
        self._task_timer.setInterval(300)
        self._task_timer.timeout.connect(self._poll_task)
        self._build_ui()
        self.refresh()

    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        head = QHBoxLayout()
        head.setSpacing(10)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(icon_pixmap("layers-2", color="#0891B2", size=22))
        icon_lbl.setFixedSize(38, 38)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet(
            "background: #ECFEFF; border: 1px solid #A5F3FC; border-radius: 10px;"
        )
        head.addWidget(icon_lbl)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.title = QLabel("数据集合并")
        self.title.setStyleSheet("font-size: 17px; font-weight: 700; color: #0F172A;")
        title_box.addWidget(self.title)
        subtitle = QLabel(
            "把多份同类型数据集（YOLO / COCO / PaddleOCR）合并为一个标准数据集，"
            "输出可直接用于模型训练"
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("font-size: 12px; color: #64748B;")
        title_box.addWidget(subtitle)
        head.addLayout(title_box, 1)
        root.addLayout(head)

        card = QFrame()
        card.setObjectName("mergeCard")
        card.setStyleSheet(_CARD_STYLE)
        cv = QVBoxLayout(card)
        cv.setContentsMargins(16, 14, 16, 14)
        cv.setSpacing(10)

        ds_head = QHBoxLayout()
        ds_head.setSpacing(8)
        ds_title = QLabel("输入数据集目录（仅支持同类型）")
        ds_title.setStyleSheet("font-size: 12px; font-weight: 700; color: #334155;")
        ds_head.addWidget(ds_title)
        ds_head.addStretch()
        self.btn_add_dir = QPushButton("添加目录…")
        self.btn_add_dir.setStyleSheet(_BTN)
        self.btn_add_dir.setIcon(fa_icon("folder-open", size=14))
        self.btn_add_dir.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add_dir.clicked.connect(self._add_folder)
        ds_head.addWidget(self.btn_add_dir)
        self.btn_remove_dir = QPushButton("移除选中")
        self.btn_remove_dir.setStyleSheet(_BTN)
        self.btn_remove_dir.setIcon(fa_icon("trash", size=14))
        self.btn_remove_dir.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_remove_dir.clicked.connect(self._remove_selected)
        ds_head.addWidget(self.btn_remove_dir)
        self.btn_clear_dirs = QPushButton("清空")
        self.btn_clear_dirs.setStyleSheet(_BTN)
        self.btn_clear_dirs.setIcon(fa_icon("eraser", size=14))
        self.btn_clear_dirs.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear_dirs.clicked.connect(self._clear_paths)
        ds_head.addWidget(self.btn_clear_dirs)
        cv.addLayout(ds_head)

        self.paths_list = QListWidget()
        self.paths_list.setMinimumHeight(100)
        self.paths_list.setSelectionMode(
            QListWidget.SelectionMode.ExtendedSelection
        )
        self.paths_list.setStyleSheet(
            "QListWidget { border: 1px solid #E2E8F0; border-radius: 8px;"
            " padding: 4px; font-size: 12px; color: #334155; background: #F8FAFC; }"
            "QListWidget::item { padding: 4px 6px; }"
            "QListWidget::item:selected { background: #EFF6FF; color: #1D4ED8; }"
        )
        self.paths_list.setToolTip("选择多个已导出的同类型数据集目录；顺序决定合并读取顺序")
        cv.addWidget(self.paths_list)

        opt_row = QHBoxLayout()
        opt_row.setSpacing(10)
        self.chk_copy = QCheckBox("复制图片到合并目录")
        self.chk_copy.setChecked(True)
        self.chk_copy.setStyleSheet("font-size: 12px; color: #475569;")
        opt_row.addWidget(self.chk_copy)
        lbl_cls = QLabel("类别：")
        lbl_cls.setStyleSheet(_FIELD_LBL)
        opt_row.addWidget(lbl_cls)
        self.class_combo = QComboBox()
        self.class_combo.addItem("按类别名合并并重映射", "union")
        self.class_combo.addItem("类别必须完全一致", "strict")
        opt_row.addWidget(self.class_combo)
        lbl_conf = QLabel("重名：")
        lbl_conf.setStyleSheet(_FIELD_LBL)
        opt_row.addWidget(lbl_conf)
        self.conflict_combo = QComboBox()
        self.conflict_combo.addItem("自动重命名", "rename")
        self.conflict_combo.addItem("跳过", "skip")
        self.conflict_combo.addItem("覆盖", "overwrite")
        opt_row.addWidget(self.conflict_combo)
        lbl_split = QLabel("划分：")
        lbl_split.setStyleSheet(_FIELD_LBL)
        opt_row.addWidget(lbl_split)
        self.split_combo = QComboBox()
        self.split_combo.addItem("保留源划分", "keep")
        self.split_combo.addItem("合并后重新划分", "resplit")
        opt_row.addWidget(self.split_combo)
        opt_row.addStretch()
        cv.addLayout(opt_row)

        self.split_options = QWidget()
        split_row = QHBoxLayout(self.split_options)
        split_row.setContentsMargins(0, 0, 0, 0)
        split_row.setSpacing(8)
        lbl_val = QLabel("验证集比例：")
        lbl_val.setStyleSheet(_FIELD_LBL)
        split_row.addWidget(lbl_val)
        self.val_spin = QDoubleSpinBox()
        self.val_spin.setRange(0.0, 0.9)
        self.val_spin.setSingleStep(0.05)
        self.val_spin.setDecimals(2)
        self.val_spin.setValue(0.2)
        split_row.addWidget(self.val_spin)
        lbl_test = QLabel("测试集比例：")
        lbl_test.setStyleSheet(_FIELD_LBL)
        split_row.addWidget(lbl_test)
        self.test_spin = QDoubleSpinBox()
        self.test_spin.setRange(0.0, 0.9)
        self.test_spin.setSingleStep(0.05)
        self.test_spin.setDecimals(2)
        self.test_spin.setValue(0.0)
        split_row.addWidget(self.test_spin)
        lbl_seed = QLabel("种子：")
        lbl_seed.setStyleSheet(_FIELD_LBL)
        split_row.addWidget(lbl_seed)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        split_row.addWidget(self.seed_spin)
        split_row.addStretch()
        cv.addWidget(self.split_options)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        lbl_out = QLabel("输出目录：")
        lbl_out.setStyleSheet(_FIELD_LBL)
        out_row.addWidget(lbl_out)
        self.dir_edit = QLineEdit("")
        self.dir_edit.setStyleSheet(
            "QLineEdit { border: 1px solid #E2E8F0; border-radius: 8px;"
            " padding: 5px 9px; font-size: 12px; background: #FFFFFF;"
            " color: #334155; }"
        )
        out_row.addWidget(self.dir_edit, 1)
        self.btn_browse_out = QPushButton("选择…")
        self.btn_browse_out.setStyleSheet(_BTN)
        self.btn_browse_out.setIcon(fa_icon("folder-open", size=14))
        self.btn_browse_out.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_browse_out.clicked.connect(self._browse_output)
        out_row.addWidget(self.btn_browse_out)
        cv.addLayout(out_row)
        root.addWidget(card)

        act = QHBoxLayout()
        act.setSpacing(8)
        self.btn_start = QPushButton("开始合并")
        self.btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_start.setStyleSheet(_PRIMARY)
        self.btn_start.setIcon(
            fa_icon("layers-2", normal="#FFFFFF", active="#FFFFFF", on="#FFFFFF", size=16)
        )
        self.btn_start.clicked.connect(self.start_merge)
        self.btn_stop = QPushButton("停止合并")
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.setStyleSheet(_STOP_BTN)
        self.btn_stop.setIcon(fa_icon("circle-stop", normal="#DC2626", active="#B91C1C", size=14))
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._cancel_task)
        self.btn_open = QPushButton("打开输出文件夹")
        self.btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open.setStyleSheet(_BTN)
        self.btn_open.setIcon(fa_icon("folder-open", size=14))
        self.btn_open.clicked.connect(self._open_output)
        act.addWidget(self.btn_start)
        act.addWidget(self.btn_stop)
        act.addWidget(self.btn_open)
        act.addStretch()
        root.addLayout(act)

        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.task_status_label = QLabel("就绪（合并任务在后台执行）")
        self.task_status_label.setStyleSheet("font-size: 12px; color: #475569;")
        status_row.addWidget(self.task_status_label, 1)
        self.task_progress = QProgressBar()
        self.task_progress.setRange(0, 100)
        self.task_progress.setValue(0)
        self.task_progress.setFixedWidth(180)
        self.task_progress.setStyleSheet(
            "QProgressBar { border: 1px solid #D5DDE9; border-radius: 7px;"
            " background: #F8FAFC; text-align: center; font-size: 11px;"
            " color: #334155; height: 16px; }"
            "QProgressBar::chunk { background: #0891B2; border-radius: 6px; }"
        )
        self.task_progress.setVisible(False)
        status_row.addWidget(self.task_progress)
        root.addLayout(status_row)

        log_head = QHBoxLayout()
        log_head.setSpacing(6)
        log_icon = QLabel()
        log_icon.setPixmap(icon_pixmap("file-text", color="#64748B", size=14))
        log_head.addWidget(log_icon)
        log_title = QLabel("合并日志 / 结果")
        log_title.setStyleSheet("font-size: 12px; font-weight: 700; color: #334155;")
        log_head.addWidget(log_title)
        log_head.addStretch()
        root.addLayout(log_head)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setStyleSheet(
            "QPlainTextEdit { border: 1px solid #1E293B; border-radius: 10px;"
            " background: #0B1220; color: #CBD5E1; font-family: Consolas,"
            " 'Courier New', monospace; font-size: 12px; padding: 10px; }"
        )
        root.addWidget(self.log, 1)

        self.chk_copy.toggled.connect(self._on_option_changed)
        self.class_combo.currentIndexChanged.connect(self._on_option_changed)
        self.conflict_combo.currentIndexChanged.connect(self._on_option_changed)
        self.split_combo.currentIndexChanged.connect(self._on_option_changed)
        self.val_spin.valueChanged.connect(self._on_option_changed)
        self.test_spin.valueChanged.connect(self._on_option_changed)
        self.seed_spin.valueChanged.connect(self._on_option_changed)
        self.dir_edit.textChanged.connect(self._on_option_changed)

    # ------------------------------------------------------------------ #
    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._task_id is not None and not self._task_timer.isActive():
            self._task_timer.start()
            self._poll_task()

    def hideEvent(self, event) -> None:
        self._task_timer.stop()
        super().hideEvent(event)

    # ------------------------------------------------------------------ #
    def _is_resplit(self) -> bool:
        return str(self.split_combo.currentData() or "keep") == "resplit"

    def _apply_option_visibility(self) -> None:
        self.split_options.setVisible(self._is_resplit())

    def _default_output_hint(self) -> str:
        root = str(getattr(self.session, "root_dir", "") or "")
        if root:
            return os.path.join(root, "datasets", "merged_<类型>_<时间>")
        return "留空：项目 datasets/merged_<类型>_<时间>"

    def _install_paths(self, paths) -> None:
        existing = [
            self.paths_list.item(i).text() for i in range(self.paths_list.count())
        ]
        seen = {os.path.normcase(os.path.normpath(p)) for p in existing if p}
        for raw in paths or []:
            p = str(raw or "").strip()
            if not p:
                continue
            key = os.path.normcase(os.path.normpath(p))
            if key in seen:
                continue
            seen.add(key)
            self.paths_list.addItem(p)
        self._sync_params()
        self.refresh()

    def dataset_paths(self) -> list:
        return [
            self.paths_list.item(i).text()
            for i in range(self.paths_list.count())
            if self.paths_list.item(i).text().strip()
        ]

    def add_dataset_paths(self, paths) -> None:
        self._install_paths(paths)

    def _add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "选择要合并的数据集目录", os.path.expanduser("~")
        )
        if folder:
            self._install_paths([folder])

    def _remove_selected(self) -> None:
        rows = sorted(
            [self.paths_list.row(item) for item in self.paths_list.selectedItems()],
            reverse=True,
        )
        for row in rows:
            self.paths_list.takeItem(row)
        self._sync_params()
        self.refresh()

    def _clear_paths(self) -> None:
        self.paths_list.clear()
        self._sync_params()
        self.refresh()

    def _browse_output(self) -> None:
        start = self.dir_edit.text().strip() or str(
            getattr(self.session, "root_dir", "") or os.path.expanduser("~")
        )
        folder = QFileDialog.getExistingDirectory(self, "选择合并输出目录", start)
        if folder:
            self.dir_edit.setText(folder)

    def _open_output(self) -> None:
        out = self._last_output_dir or self.dir_edit.text().strip()
        if not out or not os.path.isdir(out):
            self.ws.message("输出目录还不存在，请先执行合并", 3000)
            return
        try:
            os.startfile(out)  # noqa: S606 - Windows 下打开资源管理器
        except OSError:
            self.ws.message(f"无法打开目录：{out}", 3000)

    # ------------------------------------------------------------------ #
    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        self._meta = meta or {}
        self._loading = True
        try:
            self.title.setText(str(self._meta.get("name") or "数据集合并"))
            self.paths_list.clear()
            raw_paths = params.get("dataset_paths") or []
            if isinstance(raw_paths, str):
                raw_paths = [raw_paths]
            existing = []
            seen = set()
            for p in raw_paths:
                text = str(p or "").strip()
                if not text:
                    continue
                key = os.path.normcase(os.path.normpath(text))
                if key in seen:
                    continue
                seen.add(key)
                existing.append(text)
                self.paths_list.addItem(text)
            self.dir_edit.setText(str(params.get("output_dir") or "").strip())
            self.chk_copy.setChecked(bool(params.get("copy_images", True)))
            for combo, key, default in (
                (self.class_combo, "class_strategy", "union"),
                (self.conflict_combo, "conflict_policy", "rename"),
                (self.split_combo, "split_policy", "keep"),
            ):
                idx = combo.findData(str(params.get(key) or default))
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            self.val_spin.setValue(float(params.get("val_ratio", 0.2) or 0.0))
            self.test_spin.setValue(float(params.get("test_ratio", 0.0) or 0.0))
            self.seed_spin.setValue(int(params.get("seed", 42) or 0))
            self._last_output_dir = ""
        finally:
            self._loading = False
        self._apply_option_visibility()

    def _collect_params(self) -> dict:
        return {
            "dataset_paths": self.dataset_paths(),
            "output_dir": self.dir_edit.text().strip(),
            "copy_images": self.chk_copy.isChecked(),
            "class_strategy": str(self.class_combo.currentData() or "union"),
            "conflict_policy": str(self.conflict_combo.currentData() or "rename"),
            "split_policy": str(self.split_combo.currentData() or "keep"),
            "val_ratio": float(self.val_spin.value()),
            "test_ratio": float(self.test_spin.value()),
            "seed": int(self.seed_spin.value()),
        }

    def _sync_params(self) -> None:
        if self._loading:
            return
        self.ws.update_active_node_params(self._collect_params())

    def _on_option_changed(self, *_args) -> None:
        if self._loading:
            return
        self._apply_option_visibility()
        self._sync_params()

    def refresh(self) -> None:
        if not self.dir_edit.text().strip():
            self.dir_edit.setPlaceholderText(self._default_output_hint())
        if self._task_id is None:
            self.btn_start.setEnabled(
                bool(getattr(self.session, "project_id", None))
                and bool(self.dataset_paths())
            )
        else:
            self.btn_start.setEnabled(False)

    def _set_task_running(self, running: bool) -> None:
        self.btn_start.setEnabled(
            (not running)
            and bool(getattr(self.session, "project_id", None))
            and bool(self.dataset_paths())
        )
        self.btn_stop.setEnabled(running and self._task_id is not None)
        self.btn_add_dir.setEnabled(not running)
        self.btn_remove_dir.setEnabled(not running)
        self.btn_clear_dirs.setEnabled(not running)

    def _set_status(self, text: str, color: str = "#475569", bold: bool = False) -> None:
        weight = "font-weight: 600;" if bold else ""
        self.task_status_label.setStyleSheet(f"font-size: 12px; color: {color}; {weight}")
        self.task_status_label.setText(text)

    # ------------------------------------------------------------------ #
    def start_merge(self) -> None:
        if self._task_id is not None:
            self.ws.message("已有合并任务正在运行，请等待完成或先停止", 2500)
            return
        if not getattr(self.session, "project_id", None):
            self.ws.message("请先选择或创建项目", 3000)
            return
        paths = self.dataset_paths()
        if not paths:
            self.ws.message("请先添加至少一个数据集目录", 3000)
            return
        params = self._collect_params()
        self.ws.update_active_node_params(params)
        api = get_api_client()
        try:
            job = api.start_merge_task(
                self.session.project_id,
                dataset_paths=paths,
                output_dir=params["output_dir"],
                copy_images=params["copy_images"],
                class_strategy=params["class_strategy"],
                conflict_policy=params["conflict_policy"],
                split_policy=params["split_policy"],
                val_ratio=params["val_ratio"],
                test_ratio=params["test_ratio"],
                seed=params["seed"],
            )
        except Exception as exc:  # noqa: BLE001
            self.log.appendPlainText(f"[错误] 启动合并任务失败：{exc}")
            self.ws.message(f"启动合并任务失败：{exc}", 4000)
            return
        self._task_id = int((job or {}).get("id") or 0)
        self.task_progress.setValue(0)
        self.task_progress.setVisible(True)
        self._set_task_running(True)
        self._set_status(
            f"已提交合并任务 #{self._task_id}（后台执行）…", "#0891B2", True
        )
        logs = (job or {}).get("logs") or ["已加入合并队列"]
        self.log.setPlainText("\n".join(str(line) for line in logs))
        self._task_timer.start()
        self._poll_task()

    def _poll_task(self) -> None:
        if self._task_id is None:
            self._task_timer.stop()
            return
        try:
            job = get_api_client().get_merge_task(self._task_id)
        except Exception as exc:  # noqa: BLE001
            self._task_timer.stop()
            self._task_id = None
            self._set_task_running(False)
            self._set_status(f"查询合并任务失败：{exc}", "#DC2626", True)
            self.log.appendPlainText(f"[错误] 查询合并任务失败：{exc}")
            self.ws.message(f"查询合并任务失败：{exc}", 4000)
            return
        status = str(job.get("status") or "")
        logs = [str(line) for line in (job.get("logs") or [])]
        progress = int(round(float(job.get("progress") or 0.0) * 100))
        self.task_progress.setValue(max(0, min(100, progress)))
        if status in ("pending", "running"):
            if job.get("cancel_requested"):
                prefix = "正在取消合并任务"
            elif status == "pending":
                prefix = "合并排队中"
            else:
                prefix = "合并中"
            self._set_status(
                f"{prefix}：{job.get('message') or ''}", "#0891B2", True
            )
            if logs:
                self.log.setPlainText("\n".join(logs))
            return
        self._task_timer.stop()
        job_id = self._task_id
        self._task_id = None
        self._set_task_running(False)
        if status == "success":
            self.task_progress.setValue(100)
            report = job.get("result") or {}
            out_dir = self._render_result(report)
            self._set_status(
                f"合并完成：{report.get('exported_images', 0)} 张图 · "
                f"{report.get('total_boxes', 0)} 标注 → {out_dir}",
                "#059669", True,
            )
            self.ws.message(
                f"数据集合并完成：{report.get('exported_images', 0)} 张图 · "
                f"{report.get('total_boxes', 0)} 标注 → {out_dir}",
                4500,
            )
            self.refresh()
        elif status == "cancelled":
            self._set_status(f"合并任务 #{job_id} 已取消", "#B45309", True)
            if logs:
                self.log.setPlainText("\n".join(logs))
            self.log.appendPlainText(f"[已取消] {job.get('message') or ''}")
            self.ws.message(f"合并任务 #{job_id} 已取消", 3500)
        else:
            err = str(job.get("message") or "未知错误")
            self._set_status(f"合并失败：{err}", "#DC2626", True)
            if logs:
                self.log.setPlainText("\n".join(logs))
            self.log.appendPlainText(f"[错误] {err}")
            self.ws.message(f"数据集合并失败：{err}", 4500)

    def _cancel_task(self) -> None:
        if self._task_id is None:
            return
        job_id = self._task_id
        try:
            job = get_api_client().cancel_merge_task(job_id)
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"取消合并任务失败：{exc}", 3500)
            return
        if str(job.get("status")) == "cancelled":
            self._poll_task()
        else:
            self.btn_stop.setEnabled(False)
            self._set_status(
                f"正在取消合并任务 #{job_id}…（等待检查点停止）", "#B45309", True
            )
            self._poll_task()

    def _render_result(self, report: dict) -> str:
        out_dir = os.path.abspath(
            str(report.get("output_dir") or self.dir_edit.text().strip() or "")
        )
        self._last_output_dir = out_dir
        lines = [
            str(report.get("summary") or "数据集合并完成"),
            "",
            "合并来源：",
        ]
        for src in report.get("sources") or []:
            if not isinstance(src, dict):
                continue
            lines.append(
                f"  - {src.get('path', '')} [{src.get('task_type', '')}] "
                f"{src.get('images', 0)} 图 / {src.get('boxes', 0)} 标注"
            )
        lines.append("")
        lines.append(f"输出目录：{out_dir}")
        lines.append("产物：data.yaml / classes.txt / labels / images / manifest.json"
                     if str(report.get("task_type", "")).startswith("yolo")
                     else "产物：manifest.json / 标注与图片目录")
        self.log.setPlainText("\n".join(lines))
        return out_dir
