"""统一导出数据集页 —— YOLO / COCO / PaddleOCR 格式，输出到项目目录。"""
from __future__ import annotations

import os
import threading

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client
from frontend.tools_registry import annotation_output_tool, get_tool
from frontend.ui.common.fa_icons import fa_icon, icon_pixmap

_FRONTEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DEFAULT_OUT = os.path.join(_FRONTEND_ROOT, "datasets")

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
    "QFrame#exportCard { background: #FFFFFF; border: 1px solid #E6EAF2;"
    " border-radius: 12px; }"
)

_STOP_BTN = """
QPushButton { background: #FFFFFF; color: #B91C1C; border: 1px solid #FECACA;
  border-radius: 8px; padding: 5px 12px; font-size: 12px; }
QPushButton:hover { background: #FEF2F2; border-color: #FCA5A5; }
QPushButton:disabled { color: #E2E8F0; border-color: #F1F5F9; background: #FFFFFF; }
"""

_FORMAT_LABELS = {
    "yolo_det": "YOLO 检测",
    "yolo_seg": "YOLO 实例分割",
    "yolo_obb": "YOLO 旋转框 OBB",
    "yolo_pose": "YOLO 姿态 Pose",
    "yolo_cls": "YOLO 分类 Classify",
    "coco_det": "COCO 检测",
    "coco_seg": "COCO 实例分割",
    "paddleocr_det": "PaddleOCR 检测 det",
    "paddleocr_rec": "PaddleOCR 识别 rec",
}


class ExportPage(QWidget):
    """统一导出数据集页（单节点支持 YOLO / COCO / PaddleOCR 格式）。"""

    preview_ready = pyqtSignal(int, object)
    preview_failed = pyqtSignal(int, str)

    def __init__(self, ws) -> None:
        super().__init__()
        self.ws = ws
        self.session = ws.session
        self._node_id = ""
        self._tool_id = "export_dataset"
        self._meta: dict = {}
        self._manual_dir = False
        self._loading = False
        self._last_output_dir = ""
        self._preview_gen = 0
        self._preview_ctx: dict = {}
        self._task_id = None
        self._task_timer = QTimer(self)
        self._task_timer.setInterval(300)
        self._task_timer.timeout.connect(self._poll_task)
        self.preview_ready.connect(self._on_preview_ready)
        self.preview_failed.connect(self._on_preview_failed)
        self._build_ui()
        self.refresh()

    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        # 标题区
        head = QHBoxLayout()
        head.setSpacing(10)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(icon_pixmap("package", color="#2563EB", size=22))
        icon_lbl.setFixedSize(38, 38)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet(
            "background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 10px;"
        )
        head.addWidget(icon_lbl)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.title = QLabel("导出数据集 · 多格式导出")
        self.title.setStyleSheet(
            "font-size: 17px; font-weight: 700; color: #0F172A;"
        )
        title_box.addWidget(self.title)
        subtitle = QLabel("选择导出格式、图片来源与数据集划分，一键生成可直接训练的标注数据集")
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("font-size: 12px; color: #64748B;")
        title_box.addWidget(subtitle)
        head.addLayout(title_box, 1)
        root.addLayout(head)

        # 选项卡片
        card = QFrame()
        card.setObjectName("exportCard")
        card.setStyleSheet(_CARD_STYLE)
        cv = QVBoxLayout(card)
        cv.setContentsMargins(16, 14, 16, 14)
        cv.setSpacing(10)

        opt = QHBoxLayout()
        opt.setSpacing(14)
        self.chk_auto = QCheckBox("包含 AI 预标注（默认仅人工真值）")
        self.chk_auto.setStyleSheet("font-size: 12px; color: #475569;")
        self.chk_copy = QCheckBox("复制图片到数据集目录")
        self.chk_copy.setChecked(True)
        self.chk_copy.setStyleSheet("font-size: 12px; color: #475569;")
        self.chk_configs = QCheckBox("生成训练框架配置(COCO)")
        self.chk_configs.setStyleSheet("font-size: 12px; color: #475569;")
        self.chk_configs.setVisible(False)
        self.chk_merge_sources = QCheckBox("合并上游来源为单个数据集")
        self.chk_merge_sources.setStyleSheet("font-size: 12px; color: #475569;")
        self.chk_merge_sources.setToolTip(
            "勾选后把导出节点上游各标注集合并为一个数据集；取消则按来源分别导出"
        )
        opt.addWidget(self.chk_auto)
        opt.addWidget(self.chk_copy)
        opt.addWidget(self.chk_configs)
        opt.addWidget(self.chk_merge_sources)
        self.btn_preview = QPushButton("刷新统计")
        self.btn_preview.setStyleSheet(_BTN)
        self.btn_preview.setIcon(fa_icon("refresh-cw", size=14))
        self.btn_preview.setCursor(Qt.CursorShape.PointingHandCursor)
        opt.addStretch()
        opt.addWidget(self.btn_preview)
        cv.addLayout(opt)

        # 数据集格式 / 图片来源 / 划分（统一导出：YOLO / COCO / PaddleOCR）
        self.ds_options = QWidget()
        ds_row = QHBoxLayout(self.ds_options)
        ds_row.setContentsMargins(0, 0, 0, 0)
        ds_row.setSpacing(8)
        lbl_fmt = QLabel("格式：")
        lbl_fmt.setStyleSheet(_FIELD_LBL)
        ds_row.addWidget(lbl_fmt)
        self.format_combo = QComboBox()
        for value, label in _FORMAT_LABELS.items():
            self.format_combo.addItem(label, value)
        ds_row.addWidget(self.format_combo)
        lbl_src = QLabel("图片来源：")
        lbl_src.setStyleSheet(_FIELD_LBL)
        ds_row.addWidget(lbl_src)
        self.source_combo = QComboBox()
        self.source_combo.addItem("原图", "original")
        self.source_combo.addItem("流程预处理后", "preprocessed")
        self.source_combo.setToolTip("选择流程预处理后，将按流程中的预处理节点生成图片并映射标注坐标")
        ds_row.addWidget(self.source_combo)
        self.split_options = QWidget()
        split_row = QHBoxLayout(self.split_options)
        split_row.setContentsMargins(0, 0, 0, 0)
        split_row.setSpacing(8)
        lbl_val = QLabel("验证：")
        lbl_val.setStyleSheet(_FIELD_LBL)
        split_row.addWidget(lbl_val)
        self.val_spin = QDoubleSpinBox()
        self.val_spin.setRange(0.0, 0.9)
        self.val_spin.setSingleStep(0.05)
        self.val_spin.setDecimals(2)
        self.val_spin.setValue(0.2)
        split_row.addWidget(self.val_spin)
        lbl_test = QLabel("测试：")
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
        ds_row.addWidget(self.split_options)
        ds_row.addStretch()
        cv.addWidget(self.ds_options)

        dir_row = QHBoxLayout()
        dir_row.setSpacing(8)
        lbl_dir = QLabel("输出目录：")
        lbl_dir.setStyleSheet(_FIELD_LBL)
        dir_row.addWidget(lbl_dir)
        self.dir_edit = QLineEdit("")
        self.dir_edit.setReadOnly(True)
        self.dir_edit.setStyleSheet(
            "QLineEdit { border: 1px solid #E2E8F0; border-radius: 8px;"
            " padding: 5px 9px; font-size: 12px; background: #F8FAFC;"
            " color: #334155; }"
        )
        dir_row.addWidget(self.dir_edit, 1)
        self.btn_browse = QPushButton("更改…")
        self.btn_browse.setStyleSheet(_BTN)
        self.btn_browse.setIcon(fa_icon("folder-open", size=14))
        self.btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        dir_row.addWidget(self.btn_browse)
        cv.addLayout(dir_row)
        root.addWidget(card)

        self.preview_label = QLabel("")
        self.preview_label.setWordWrap(True)
        self.preview_label.setStyleSheet(
            "font-size: 12px; color: #475569; background: #F0F7FF;"
            " border: 1px solid #BFDBFE; border-radius: 10px; padding: 12px;"
        )
        root.addWidget(self.preview_label)

        act = QHBoxLayout()
        act.setSpacing(8)
        self.btn_generate = QPushButton("导出数据集")
        self.btn_generate.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_generate.setStyleSheet(_PRIMARY)
        self.btn_generate.setIcon(
            fa_icon("package", normal="#FFFFFF", active="#FFFFFF", on="#FFFFFF", size=16)
        )
        self.btn_open = QPushButton("打开输出文件夹")
        self.btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open.setStyleSheet(_BTN)
        self.btn_open.setIcon(fa_icon("folder-open", size=14))
        self.btn_cancel_task = QPushButton("停止导出")
        self.btn_cancel_task.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel_task.setStyleSheet(_STOP_BTN)
        self.btn_cancel_task.setIcon(fa_icon("circle-stop", normal="#DC2626", active="#B91C1C", size=14))
        self.btn_cancel_task.setToolTip("取消当前导出任务（在检查点停止）")
        self.btn_cancel_task.setEnabled(False)
        self.btn_cancel_task.clicked.connect(self._cancel_task)
        act.addWidget(self.btn_generate)
        act.addWidget(self.btn_cancel_task)
        act.addWidget(self.btn_open)
        act.addStretch()
        root.addLayout(act)

        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.task_status_label = QLabel("就绪（导出任务在后台执行）")
        self.task_status_label.setStyleSheet("font-size: 12px; color: #475569;")
        status_row.addWidget(self.task_status_label, 1)
        self.task_progress = QProgressBar()
        self.task_progress.setRange(0, 100)
        self.task_progress.setValue(0)
        self.task_progress.setFixedWidth(180)
        self.task_progress.setTextVisible(True)
        self.task_progress.setStyleSheet(
            "QProgressBar { border: 1px solid #D5DDE9; border-radius: 7px;"
            " background: #F8FAFC; text-align: center; font-size: 11px;"
            " color: #334155; height: 16px; }"
            "QProgressBar::chunk { background: #2563EB; border-radius: 6px; }"
        )
        self.task_progress.setVisible(False)
        status_row.addWidget(self.task_progress)
        root.addLayout(status_row)

        log_head = QHBoxLayout()
        log_head.setSpacing(6)
        log_icon = QLabel()
        log_icon.setPixmap(icon_pixmap("file-text", color="#64748B", size=14))
        log_head.addWidget(log_icon)
        log_title = QLabel("导出日志")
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

        self.chk_auto.toggled.connect(self._on_option_changed)
        self.chk_copy.toggled.connect(self._on_option_changed)
        self.chk_configs.toggled.connect(self._on_option_changed)
        self.chk_merge_sources.toggled.connect(self._on_option_changed)
        self.format_combo.currentIndexChanged.connect(self._on_option_changed)
        self.source_combo.currentIndexChanged.connect(self._on_option_changed)
        self.val_spin.valueChanged.connect(self._on_option_changed)
        self.test_spin.valueChanged.connect(self._on_option_changed)
        self.seed_spin.valueChanged.connect(self._on_option_changed)
        self.btn_preview.clicked.connect(self.refresh)
        self.btn_browse.clicked.connect(self._browse)
        self.btn_generate.clicked.connect(self.generate)
        self.btn_open.clicked.connect(self._open_output)
        self.btn_cancel_task.clicked.connect(self._cancel_task)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._task_id is not None and not self._task_timer.isActive():
            self._task_timer.start()
            self._poll_task()

    def hideEvent(self, event) -> None:
        self._task_timer.stop()
        super().hideEvent(event)

    # ------------------------------------------------------------------ #
    def _format(self) -> str:
        data = self.format_combo.currentData()
        return str(data or "yolo_det")

    def _is_ocr(self, fmt: str = "") -> bool:
        return str(fmt or self._format()).startswith("paddleocr")

    def _mode(self) -> str:
        return "rec" if self._format().endswith("_rec") else "det"

    def _format_label(self, fmt: str = "") -> str:
        key = str(fmt or self._format())
        return _FORMAT_LABELS.get(key, key)

    def _image_source(self) -> str:
        return self.source_combo.currentData() or "original"

    def _format_folder(self) -> str:
        return self._format()

    def _apply_format_visibility(self) -> None:
        is_ocr = self._is_ocr()
        self.split_options.setVisible(not is_ocr)
        self.chk_configs.setVisible(
            (not is_ocr) and self._format().startswith("coco")
        )
        name = str(self._meta.get("name") or "导出数据集")
        self.title.setText(f"{name} · {self._format_label()}")

    def _default_dir(self) -> str:
        root = getattr(self.session, "root_dir", "") or ""
        if root:
            return os.path.join(root, "datasets")
        return _DEFAULT_OUT

    def _update_dir_display(self) -> None:
        if not self._manual_dir:
            self.dir_edit.setText(self._default_dir())

    def _current_dir(self) -> str:
        text = self.dir_edit.text().strip()
        return text or self._default_dir()

    def _merge_sources(self) -> bool:
        chk = getattr(self, "chk_merge_sources", None)
        return bool(chk is not None and chk.isChecked())

    def _source_set_ids(self) -> list:
        """从前端流程 links 解析当前导出节点可达的上游标注集。"""
        ctrl = getattr(self.ws, "_pipeline_ctrl", None)
        if ctrl is None or not self._node_id or not hasattr(ctrl, "pipeline"):
            return []
        try:
            pipeline = ctrl.pipeline() or {}
        except Exception:  # noqa: BLE001
            return []
        nodes = {
            str(n.get("id") or ""): n
            for n in (pipeline.get("nodes") or [])
            if isinstance(n, dict)
        }
        order = {
            str(n.get("id") or ""): i
            for i, n in enumerate(pipeline.get("nodes") or [])
            if isinstance(n, dict)
        }
        rev: dict = {}
        for link in pipeline.get("links") or []:
            if not isinstance(link, dict):
                continue
            src = str(link.get("from") or "")
            dst = str(link.get("to") or "")
            if src and dst:
                rev.setdefault(dst, []).append(src)
        found = []
        stack = list(rev.get(self._node_id, []))
        visited = set()
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in nodes:
                continue
            visited.add(cur)
            node = nodes[cur]
            tool_id = str(node.get("tool_id") or "")
            if annotation_output_tool(tool_id):
                sid = str((node.get("params") or {}).get("annotation_set_id") or "").strip()
                if sid and sid not in found:
                    found.append(sid)
            stack.extend(rev.get(cur, []))
        found.sort(key=lambda sid: min(
            (order.get(nid, 9999) for nid, node in nodes.items()
             if str((node.get("params") or {}).get("annotation_set_id") or "") == sid),
            default=9999,
        ))
        return found

    def _target_dir(self) -> str:
        return os.path.join(self._current_dir(), self._format_folder())

    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        self._meta = meta
        self._loading = True
        try:
            fmt = str(params.get("format") or "yolo_det")
            if not fmt.startswith("paddleocr") and "format" not in params:
                legacy_mode = str(params.get("mode") or "").strip().lower()
                if legacy_mode in ("det", "rec"):
                    fmt = f"paddleocr_{legacy_mode}"
            idx = self.format_combo.findData(fmt)
            if idx < 0:
                idx = self.format_combo.findData("yolo_det")
            if idx >= 0:
                self.format_combo.setCurrentIndex(idx)
            idx = self.source_combo.findData(params.get("image_source", "original"))
            if idx >= 0:
                self.source_combo.setCurrentIndex(idx)
            self.val_spin.setValue(float(params.get("val_ratio", 0.2) or 0.0))
            self.test_spin.setValue(float(params.get("test_ratio", 0.0) or 0.0))
            self.seed_spin.setValue(int(params.get("seed", 42) or 0))
            self.chk_auto.setChecked(bool(params.get("include_auto", False)))
            self.chk_copy.setChecked(bool(params.get("copy_images", True)))
            self.chk_configs.setChecked(bool(params.get("generate_configs", False)))
            self.chk_merge_sources.setChecked(
                bool(params.get("merge_sources", False))
            )
            out = str(params.get("output_dir") or "").strip()
            self._manual_dir = bool(out)
            self._last_output_dir = ""
            self.dir_edit.setText(out if out else self._default_dir())
        finally:
            self._loading = False
        self._apply_format_visibility()

    def set_tool_info(self, name: str) -> None:
        self.title.setText(f"{name}")

    def _on_option_changed(self, *_args) -> None:
        if self._loading:
            return
        if not self._manual_dir:
            self._update_dir_display()
        self._apply_format_visibility()
        self.ws.update_active_node_params(self._collect_params())
        self.refresh()

    def _collect_params(self) -> dict:
        return {
            "format": self._format(),
            "image_source": self._image_source(),
            "val_ratio": float(self.val_spin.value()),
            "test_ratio": float(self.test_spin.value()),
            "seed": int(self.seed_spin.value()),
            "generate_configs": self.chk_configs.isChecked(),
            "node_id": self._node_id,
            "source_set_ids": self._source_set_ids(),
            "merge_sources": self.chk_merge_sources.isChecked(),
            "include_auto": self.chk_auto.isChecked(),
            "copy_images": self.chk_copy.isChecked(),
            "output_dir": self._current_dir() if self._manual_dir else "",
        }

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择数据集输出目录", self._current_dir())
        if folder:
            self._manual_dir = True
            self.dir_edit.setText(folder)
            self.ws.update_active_node_params(self._collect_params())
            self.refresh()

    def _open_output(self) -> None:
        out = self._last_output_dir or self._target_dir()
        if not os.path.isdir(out):
            out = self._current_dir()
        if not os.path.isdir(out):
            self.ws.message("输出目录还不存在，请先生成数据集", 3000)
            return
        try:
            os.startfile(out)  # noqa: S606 - Windows 下打开资源管理器
        except OSError:
            self.ws.message(f"无法打开目录：{out}", 3000)

    # ------------------------------------------------------------------ #
    def _set_task_running(self, running: bool) -> None:
        self.btn_generate.setEnabled(
            (not running) and bool(self.session.samples) and bool(self.session.project_id)
        )
        self.btn_cancel_task.setEnabled(running and self._task_id is not None)

    def _set_task_status(self, text: str, color: str = "#475569", bold: bool = False) -> None:
        weight = "font-weight: 600;" if bold else ""
        self.task_status_label.setStyleSheet(f"font-size: 12px; color: {color}; {weight}")
        self.task_status_label.setText(text)

    def refresh(self) -> None:
        self._update_dir_display()
        s = self.session
        if not s.samples or not s.project_id:
            self._preview_gen += 1
            self.preview_label.setText(
                "尚无数据：请先通过「加载图片」选择文件夹并完成标注。"
            )
            if self._task_id is None:
                self.btn_generate.setEnabled(False)
            return
        if self._task_id is None:
            self.btn_generate.setEnabled(True)
        flush = getattr(self.ws, "flush_pipeline", None)
        if callable(flush):
            flush()
        fmt = self._format()
        is_ocr = self._is_ocr(fmt)
        ctx = {
            "project_id": int(s.project_id),
            "include_auto": self.chk_auto.isChecked(),
            "is_paddle": is_ocr,
            "mode": self._mode(),
            "format": fmt,
            "fmt": fmt,
            "node_id": self._node_id,
            "source_set_ids": self._source_set_ids(),
            "merge_sources": self._merge_sources(),
            "requested_source": self._image_source(),
            "sample_count": len(s.samples),
            "no_manual": sum(1 for sm in s.samples if s.has_manual(sm)),
            "target_dir": self._target_dir(),
            "val": float(self.val_spin.value()),
            "test": float(self.test_spin.value()),
            "seed": int(self.seed_spin.value()),
            "configs": self.chk_configs.isChecked(),
        }
        token = self._preview_gen + 1
        self._preview_gen = token
        self._preview_ctx = ctx
        self.preview_label.setText("正在统计导出效果…")
        threading.Thread(
            target=self._fetch_preview, args=(token, ctx), daemon=True
        ).start()

    def _fetch_preview(self, token: int, ctx: dict) -> None:
        try:
            api = get_api_client()
            st = api.preview_export(
                ctx["project_id"],
                include_auto=ctx["include_auto"],
                format=ctx["fmt"],
                image_source=ctx["requested_source"],
                node_id=ctx.get("node_id", ""),
                source_set_ids=list(ctx.get("source_set_ids") or []),
                merge_sources=bool(ctx.get("merge_sources", False)),
            )
            self.preview_ready.emit(int(token), st)
        except Exception as exc:  # noqa: BLE001
            self.preview_failed.emit(int(token), str(exc))

    def _on_preview_ready(self, token: int, st: object) -> None:
        if int(token) != self._preview_gen:
            return
        ctx = dict(self._preview_ctx)
        data = st if isinstance(st, dict) else {}
        requested = str(ctx.get("requested_source") or "original")
        effective = str(data.get("image_source") or "original")
        chain = [str(c) for c in (data.get("preprocess_chain") or [])]
        fallback = str(data.get("fallback_note") or "")
        cached = int(data.get("cached_derived") or 0)
        if requested == "preprocessed":
            if effective == "preprocessed":
                chain_text = " → ".join(chain) if chain else "无"
                img_note = (
                    f"流程预处理后（链：{chain_text}；已缓存派生图 {cached} 张）"
                )
            else:
                img_note = f"原图（回退：{fallback or '上游未配置预处理节点'}）"
        else:
            img_note = "原图"
        src = "人工 + AI" if ctx.get("include_auto") else "仅人工真值"
        sources = data.get("sources") or []
        source_names = " / ".join(
            str(src.get("annotation_set_id") or "") for src in sources if isinstance(src, dict)
        ) or "未连接上游标注集"
        merge_scope = (
            "合并上游来源" if ctx.get("merge_sources") and len(sources) > 1
            else f"上游来源：{source_names}"
        )
        if ctx.get("is_paddle"):
            mode = ctx.get("mode") or "det"
            self.preview_label.setText(
                f"{merge_scope}　来源：{src}　样本 {ctx.get('sample_count', 0)} 张\n"
                f"图片源：{img_note}\n"
                f"将导出 PaddleOCR 模式 {mode}：{data.get('images', 0)} 张图 · "
                f"{data.get('boxes', 0)} 个文本框（含文本 {data.get('texts', 0)} 条）\n"
                f"输出：{ctx.get('target_dir')}"
                + (f"\n（{data.get('empty', 0)} 张无有效OCR标注会被跳过）"
                   if data.get("empty") else "")
            )
            return
        self.preview_label.setText(
            f"{merge_scope} · 格式：{ctx.get('format')}　来源：{src}\n"
            f"图片源：{img_note}\n"
            f"样本 {ctx.get('sample_count', 0)} 张 · 人工已标注 {ctx.get('no_manual', 0)} 张\n"
            f"将导出：{data.get('images', 0)} 张图 · {data.get('boxes', 0)} 条标注 · "
            f"{data.get('classes', 0)} 个类别\n"
            f"划分：train / val={float(ctx.get('val', 0.0)):.2f} / "
            f"test={float(ctx.get('test', 0.0)):.2f} · seed={int(ctx.get('seed', 42))}\n"
            f"输出：{ctx.get('target_dir')}"
            + (f"\n（{data.get('empty', 0)} 张无有效标注会被跳过）"
               if data.get("empty") else "")
        )

    def _on_preview_failed(self, token: int, err: str) -> None:
        if int(token) != self._preview_gen:
            return
        self.preview_label.setText(f"导出统计计算失败：{err}")

    # ------------------------------------------------------------------ #
    def generate(self) -> None:
        if self._task_id is not None:
            self.ws.message("已有导出任务正在运行，请等待完成或先停止", 2500)
            return
        if not self.session.samples:
            self.ws.message("没有数据可导出：请先加载图片并标注", 3000)
            return
        if not self.session.project_id:
            self.ws.message("未绑定项目，无法导出", 3000)
            return
        out = self._current_dir()
        self.ws.update_active_node_params(self._collect_params())
        self.session.flush_pending()
        flush = getattr(self.ws, "flush_pipeline", None)
        if callable(flush):
            flush()
        api = get_api_client()
        is_ocr = self._is_ocr()
        source_ids = self._source_set_ids()
        node_id = self._node_id
        merge_sources = self.chk_merge_sources.isChecked()
        try:
            if is_ocr:
                job = api.start_export_paddleocr_task(
                    project_id=self.session.project_id,
                    output_dir=out,
                    mode=self._mode(),
                    include_auto=self.chk_auto.isChecked(),
                    copy_images=self.chk_copy.isChecked(),
                    image_source=self._image_source(),
                    node_id=node_id,
                    source_set_ids=source_ids,
                    merge_sources=merge_sources,
                )
            else:
                job = api.start_export_dataset_task(
                    project_id=self.session.project_id,
                    output_dir=out,
                    include_auto=self.chk_auto.isChecked(),
                    copy_images=self.chk_copy.isChecked(),
                    format=self._format(),
                    image_source=self._image_source(),
                    val_ratio=float(self.val_spin.value()),
                    test_ratio=float(self.test_spin.value()),
                    seed=int(self.seed_spin.value()),
                    generate_configs=self.chk_configs.isChecked(),
                    node_id=node_id,
                    source_set_ids=source_ids,
                    merge_sources=merge_sources,
                )
        except Exception as exc:  # noqa: BLE001
            self.log.appendPlainText(f"[错误] 启动导出任务失败：{exc}")
            self.ws.message(f"导出失败：{exc}", 4000)
            return
        self._task_id = int((job or {}).get("id") or 0)
        self._task_is_ocr = is_ocr
        self._task_mode = self._mode()
        self.task_progress.setValue(0)
        self.task_progress.setVisible(True)
        self._set_task_running(True)
        self._set_task_status(
            f"已提交导出任务 #{self._task_id}（后台执行）…", "#2563EB", True
        )
        logs = (job or {}).get("logs") or ["已加入导出队列"]
        self.log.setPlainText("\n".join(str(line) for line in logs))
        self._task_timer.start()
        self._poll_task()

    def _poll_task(self) -> None:
        if self._task_id is None:
            self._task_timer.stop()
            return
        try:
            job = get_api_client().get_export_task(self._task_id)
        except Exception as exc:  # noqa: BLE001
            self._task_timer.stop()
            self._task_id = None
            self._set_task_running(False)
            self._set_task_status(f"查询导出任务失败：{exc}", "#DC2626", True)
            self.log.appendPlainText(f"[错误] 查询导出任务失败：{exc}")
            self.ws.message(f"查询导出任务失败：{exc}", 4000)
            return
        status = str(job.get("status") or "")
        logs = [str(line) for line in (job.get("logs") or [])]
        progress = int(round(float(job.get("progress") or 0.0) * 100))
        self.task_progress.setValue(max(0, min(100, progress)))
        if status in ("pending", "running"):
            if job.get("cancel_requested"):
                prefix = "正在取消导出任务"
            elif status == "pending":
                prefix = "导出排队中"
            else:
                prefix = "导出中"
            self._set_task_status(
                f"{prefix}：{job.get('message') or ''}", "#2563EB", True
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
            report_dir = self._render_report(report)
            exported = int(report.get("exported_images", 0) or 0)
            if exported:
                self._set_task_status(
                    f"导出完成：{exported} 张图 · {report.get('total_boxes', 0)} 标注 → {report_dir}",
                    "#059669", True,
                )
                self.ws.message(
                    f"数据集已生成：{exported} 条 · {report.get('total_boxes', 0)} 标注 → {report_dir}",
                    4000,
                )
            else:
                self._set_task_status("导出完成，但没有可用的有效标注", "#B45309", True)
                self.ws.message("未导出图片：没有可用的有效标注", 4000)
            self.refresh()
        elif status == "cancelled":
            self._set_task_status(f"导出任务 #{job_id} 已取消", "#B45309", True)
            if logs:
                self.log.setPlainText("\n".join(logs))
            self.log.appendPlainText(f"[已取消] {job.get('message') or ''}")
            self.ws.message(f"导出任务 #{job_id} 已取消", 3500)
        else:
            err = str(job.get("message") or "未知错误")
            self._set_task_status(f"导出失败：{err}", "#DC2626", True)
            if logs:
                self.log.setPlainText("\n".join(logs))
            self.log.appendPlainText(f"[错误] {err}")
            self.ws.message(f"导出失败：{err}", 4500)

    def _cancel_task(self) -> None:
        if self._task_id is None:
            return
        job_id = self._task_id
        try:
            job = get_api_client().cancel_export_task(job_id)
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"取消导出任务失败：{exc}", 3500)
            return
        if str(job.get("status")) == "cancelled":
            self._poll_task()
        else:
            self.btn_cancel_task.setEnabled(False)
            self._set_task_status(
                f"正在取消导出任务 #{job_id}…（等待检查点停止）", "#B45309", True
            )
            self._poll_task()

    def _render_report(self, report: dict) -> str:
        report_dir = os.path.abspath(report.get("output_dir", "") or self._target_dir())
        self._last_output_dir = report_dir
        is_ocr = bool(getattr(self, "_task_is_ocr", self._is_ocr()))
        mode = str(getattr(self, "_task_mode", self._mode()))
        exports = report.get("exports") or []
        lines = [
            report.get("summary", ""),
            "",
            "生成产物：",
        ]
        if exports:
            for exp in exports:
                if not isinstance(exp, dict):
                    continue
                lines.append(
                    f"  - {exp.get('output_dir', '')}："
                    f"{exp.get('exported_images', 0)} 图 / {exp.get('total_boxes', 0)} 标注"
                )
            lines += ["", f"  {report_dir}", "  └─ 各来源独立数据集目录"]
        else:
            lines += [
                f"  {report_dir}",
                "  ├─ validation.json · export_log.txt",
                "  ├─ manifest.json",
            ]
        if is_ocr:
            label_file = "label.txt" if mode == "det" else "rec_gt.txt"
            lines.append(f"  ├─ {label_file}")
            lines.append("  └─ images/*")
        else:
            fmt = report.get("format") or self._format()
            if fmt == "yolo_cls":
                lines.append("  ├─ train/ · val/（按类别子目录存放图片）")
                lines.append("  ├─ data.yaml / classes.txt")
                lines.append("  └─ manifest.json")
            elif fmt.startswith("coco"):
                lines.append("  ├─ annotations/instances_train.json · instances_val.json")
                lines.append("  ├─ images/train · images/val")
                if (report.get("splits") or {}).get("test"):
                    lines.append("  │  └─ images/test")
                if fmt.startswith("coco") and self.chk_configs.isChecked():
                    lines.append("  ├─ configs/ultralytics_coco.yaml · mmdetection_README.md")
                lines.append("  └─ manifest.json")
            else:
                lines.append("  ├─ data.yaml / classes.txt")
                lines.append("  ├─ labels/train · labels/val")
                lines.append("  ├─ images/train · images/val")
                if report.get("splits", {}).get("test"):
                    lines.append("  │  └─ test 划分")
                lines.append("  └─ manifest.json")
        exported = report.get("exported_images", 0)
        if exported == 0:
            lines.append("")
            lines.append("⚠ 没有任何包含有效标注的图片被导出（请先标注，或勾选包含 AI 预标注）。")
        self.log.setPlainText("\n".join(lines))
        return report_dir
