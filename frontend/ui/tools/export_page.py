"""导出数据集工具页 —— YOLO 检测 / PaddleOCR 检测与识别格式，输出到项目目录。"""
from __future__ import annotations

import os

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client

_FRONTEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DEFAULT_OUT = os.path.join(_FRONTEND_ROOT, "datasets")

_LINK_STYLE = """
QPushButton { background: #10B981; color: white; border: none; border-radius: 6px;
  padding: 6px 16px; font-size: 13px; font-weight: 600; }
QPushButton:hover { background: #059669; }
QPushButton:pressed { background: #047857; }
QPushButton:disabled { background: #CBD5E1; color: #F8FAFC; }
"""

_BTN = """
QPushButton { background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px;
  padding: 4px 10px; font-size: 12px; color: #334155; }
QPushButton:hover { background: #F1F5F9; }
QPushButton:disabled { color: #CBD5E1; }
"""


class ExportPage(QWidget):
    """生成数据集导出页（支持 export_yolo / export_paddleocr 节点）。"""

    def __init__(self, ws) -> None:
        super().__init__()
        self.ws = ws
        self.session = ws.session
        self._node_id = ""
        self._tool_id = "export_yolo"
        self._meta: dict = {}
        self._manual_dir = False
        self._loading = False
        self._last_output_dir = ""
        self._build_ui()
        self.refresh()

    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.title = QLabel("生成数据集 · YOLO 检测格式导出")
        self.title.setStyleSheet(
            "font-size: 14px; font-weight: 700; color: #1E293B; padding: 2px;"
        )
        root.addWidget(self.title)

        opt = QHBoxLayout()
        opt.setSpacing(10)
        self.chk_auto = QCheckBox("包含 AI 预标注（默认仅人工真值）")
        self.chk_auto.setStyleSheet("font-size: 12px; color: #475569;")
        self.chk_copy = QCheckBox("复制图片到数据集目录")
        self.chk_copy.setChecked(True)
        self.chk_copy.setStyleSheet("font-size: 12px; color: #475569;")
        self.chk_configs = QCheckBox("生成训练框架配置(COCO)")
        self.chk_configs.setStyleSheet("font-size: 12px; color: #475569;")
        self.chk_configs.setVisible(False)
        opt.addWidget(self.chk_auto)
        opt.addWidget(self.chk_copy)
        opt.addWidget(self.chk_configs)
        self.mode_label = QLabel("OCR模式：")
        self.mode_label.setStyleSheet("font-size: 12px; color: #475569;")
        opt.addWidget(self.mode_label)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("det（检测：整图+四点框）", "det")
        self.mode_combo.addItem("rec（识别：裁剪文本图）", "rec")
        self.mode_combo.setStyleSheet(
            "QComboBox { border: 1px solid #CBD5E1; border-radius: 6px;"
            " padding: 2px 8px; font-size: 12px; background: #FFFFFF; }"
        )
        opt.addWidget(self.mode_combo)
        self.btn_preview = QPushButton("刷新统计")
        self.btn_preview.setStyleSheet(_BTN)
        self.btn_preview.setCursor(Qt.CursorShape.PointingHandCursor)
        opt.addStretch()
        opt.addWidget(self.btn_preview)
        root.addLayout(opt)

        # 数据集格式 / 图片来源 / 划分（export_yolo：YOLO 与 COCO，检测与实例分割）
        self.ds_options = QWidget()
        ds_row = QHBoxLayout(self.ds_options)
        ds_row.setContentsMargins(0, 0, 0, 0)
        ds_row.setSpacing(8)
        ds_row.addWidget(QLabel("格式："))
        self.format_combo = QComboBox()
        for label, value in (
            ("YOLO 检测", "yolo_det"),
            ("YOLO 实例分割", "yolo_seg"),
            ("YOLO 旋转框 OBB", "yolo_obb"),
            ("YOLO 姿态 Pose", "yolo_pose"),
            ("YOLO 分类 Classify", "yolo_cls"),
            ("COCO 检测", "coco_det"),
            ("COCO 实例分割", "coco_seg"),
        ):
            self.format_combo.addItem(label, value)
        self.format_combo.setStyleSheet(
            "QComboBox { border: 1px solid #CBD5E1; border-radius: 6px;"
            " padding: 2px 8px; font-size: 12px; background: #FFFFFF; }"
        )
        ds_row.addWidget(self.format_combo)
        ds_row.addWidget(QLabel("图片来源："))
        self.source_combo = QComboBox()
        self.source_combo.addItem("原图", "original")
        self.source_combo.addItem("流程预处理后", "preprocessed")
        self.source_combo.setStyleSheet(self.format_combo.styleSheet())
        self.source_combo.setToolTip("选择流程预处理后，将按流程中的预处理节点生成图片并映射标注坐标")
        ds_row.addWidget(self.source_combo)
        ds_row.addWidget(QLabel("验证："))
        self.val_spin = QDoubleSpinBox()
        self.val_spin.setRange(0.0, 0.9)
        self.val_spin.setSingleStep(0.05)
        self.val_spin.setDecimals(2)
        self.val_spin.setValue(0.2)
        ds_row.addWidget(self.val_spin)
        ds_row.addWidget(QLabel("测试："))
        self.test_spin = QDoubleSpinBox()
        self.test_spin.setRange(0.0, 0.9)
        self.test_spin.setSingleStep(0.05)
        self.test_spin.setDecimals(2)
        self.test_spin.setValue(0.0)
        ds_row.addWidget(self.test_spin)
        ds_row.addWidget(QLabel("种子："))
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        ds_row.addWidget(self.seed_spin)
        ds_row.addStretch()
        root.addWidget(self.ds_options)

        dir_row = QHBoxLayout()
        dir_row.setSpacing(6)
        dir_row.addWidget(QLabel("输出目录："))
        self.dir_edit = QLineEdit("")
        self.dir_edit.setReadOnly(True)
        self.dir_edit.setStyleSheet(
            "QLineEdit { border: 1px solid #CBD5E1; border-radius: 6px;"
            " padding: 3px 8px; font-size: 12px; background: #F8FAFC;"
            " color: #334155; }"
        )
        dir_row.addWidget(self.dir_edit, 1)
        self.btn_browse = QPushButton("更改…")
        self.btn_browse.setStyleSheet(_BTN)
        self.btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        dir_row.addWidget(self.btn_browse)
        root.addLayout(dir_row)

        self.preview_label = QLabel("")
        self.preview_label.setWordWrap(True)
        self.preview_label.setStyleSheet(
            "font-size: 12px; color: #475569; background: #F0FDF4;"
            " border: 1px solid #BBF7D0; border-radius: 6px; padding: 8px;"
        )
        root.addWidget(self.preview_label)

        act = QHBoxLayout()
        self.btn_generate = QPushButton("📦  生成数据集")
        self.btn_generate.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_generate.setStyleSheet(_LINK_STYLE)
        self.btn_open = QPushButton("打开输出文件夹")
        self.btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open.setStyleSheet(_BTN)
        act.addWidget(self.btn_generate)
        act.addWidget(self.btn_open)
        act.addStretch()
        root.addLayout(act)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setStyleSheet(
            "QPlainTextEdit { border: 1px solid #E2E8F0; border-radius: 6px;"
            " background: #0F172A; color: #E2E8F0; font-family: Consolas,"
            " 'Courier New', monospace; font-size: 12px; padding: 6px; }"
        )
        root.addWidget(self.log, 1)

        self.chk_auto.toggled.connect(self._on_option_changed)
        self.chk_copy.toggled.connect(self._on_option_changed)
        self.chk_configs.toggled.connect(self._on_option_changed)
        self.mode_combo.currentIndexChanged.connect(self._on_option_changed)
        self.format_combo.currentIndexChanged.connect(self._on_option_changed)
        self.source_combo.currentIndexChanged.connect(self._on_option_changed)
        self.val_spin.valueChanged.connect(self._on_option_changed)
        self.test_spin.valueChanged.connect(self._on_option_changed)
        self.seed_spin.valueChanged.connect(self._on_option_changed)
        self.btn_preview.clicked.connect(self.refresh)
        self.btn_browse.clicked.connect(self._browse)
        self.btn_generate.clicked.connect(self.generate)
        self.btn_open.clicked.connect(self._open_output)

    # ------------------------------------------------------------------ #
    def _mode(self) -> str:
        data = self.mode_combo.currentData()
        return data or "det"

    def _format(self) -> str:
        data = self.format_combo.currentData()
        return data or "yolo_det"

    def _image_source(self) -> str:
        return self.source_combo.currentData() or "original"

    def _format_folder(self) -> str:
        if self._tool_id == "export_paddleocr":
            return f"paddleocr_{self._mode()}"
        return self._format()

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

    def _target_dir(self) -> str:
        return os.path.join(self._current_dir(), self._format_folder())

    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        self._meta = meta
        self._loading = True
        try:
            is_ocr = tool_id == "export_paddleocr"
            for w in (self.mode_label, self.mode_combo):
                w.setVisible(is_ocr)
            self.ds_options.setVisible(not is_ocr)
            if is_ocr:
                self.title.setText(f"{meta.get('name', '导出OCR数据集')} · PaddleOCR")
                idx = self.mode_combo.findData(params.get("mode", "det"))
                if idx >= 0:
                    self.mode_combo.setCurrentIndex(idx)
            else:
                self.title.setText(f"{meta.get('name', '生成数据集')} · YOLO / COCO 导出")
                idx = self.format_combo.findData(params.get("format", "yolo_det"))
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
            self.chk_configs.setVisible(
                not is_ocr and self._format().startswith("coco")
            )
            out = str(params.get("output_dir") or "").strip()
            self._manual_dir = bool(out)
            self._last_output_dir = ""
            self.dir_edit.setText(out if out else self._default_dir())
        finally:
            self._loading = False

    def set_tool_info(self, name: str) -> None:
        self.title.setText(f"{name}")

    def _on_option_changed(self, *_args) -> None:
        if self._loading:
            return
        if not self._manual_dir:
            self._update_dir_display()
        self.chk_configs.setVisible(
            self._tool_id != "export_paddleocr" and self._format().startswith("coco")
        )
        self.ws.update_active_node_params(self._collect_params())
        self.refresh()

    def _collect_params(self) -> dict:
        params = {
            "include_auto": self.chk_auto.isChecked(),
            "copy_images": self.chk_copy.isChecked(),
            "output_dir": self._current_dir() if self._manual_dir else "",
        }
        if self._tool_id == "export_paddleocr":
            params["mode"] = self._mode()
        else:
            params.update({
                "format": self._format(),
                "image_source": self._image_source(),
                "val_ratio": float(self.val_spin.value()),
                "test_ratio": float(self.test_spin.value()),
                "seed": int(self.seed_spin.value()),
                "generate_configs": self.chk_configs.isChecked(),
            })
        return params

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
    def refresh(self) -> None:
        self._update_dir_display()
        s = self.session
        if not s.samples or not s.project_id:
            self.preview_label.setText(
                "尚无数据：请先通过「加载图片」选择文件夹并完成标注。"
            )
            self.btn_generate.setEnabled(False)
            return
        self.btn_generate.setEnabled(True)
        inc = self.chk_auto.isChecked()
        api = get_api_client()
        if self._tool_id == "export_paddleocr":
            try:
                st = api.preview_export(
                    s.project_id,
                    include_auto=inc,
                    format=f"paddleocr_{self._mode()}",
                )
            except Exception:
                st = {"images": 0, "boxes": 0, "texts": 0, "empty": 0}
            src = "人工 + AI" if inc else "仅人工真值"
            self.preview_label.setText(
                f"来源：{src}　样本 {len(s.samples)} 张\n"
                f"将导出 OCR 模式 {self._mode()}：{st.get('images', 0)} 张图 · "
                f"{st.get('boxes', 0)} 个文本框（含文本 {st.get('texts', 0)} 条）\n"
                f"输出：{self._target_dir()}"
                + (f"\n（{st.get('empty', 0)} 张无有效OCR标注会被跳过）"
                   if st.get("empty") else "")
            )
            return
        try:
            st = api.preview_export(
                s.project_id, include_auto=inc, format=self._format()
            )
        except Exception:
            st = {"images": 0, "boxes": 0, "classes": 0, "empty": 0, "no_size": 0}
        src = "人工 + AI" if inc else "仅人工真值"
        img_src = "流程预处理后" if self._image_source() == "preprocessed" else "原图"
        no_manual = sum(1 for sm in s.samples if s.has_manual(sm))
        self.preview_label.setText(
            f"格式：{self._format()} · 图片源：{img_src}　来源：{src}\n"
            f"样本 {len(s.samples)} 张 · 人工已标注 {no_manual} 张\n"
            f"将导出：{st['images']} 张图 · {st['boxes']} 条标注 · "
            f"{st['classes']} 个类别\n"
            f"划分：train / val={self.val_spin.value():.2f} / test={self.test_spin.value():.2f}"
            f" · seed={int(self.seed_spin.value())}\n输出：{self._target_dir()}"
            + (f"\n（{st.get('empty', 0)} 张无有效标注会被跳过）" if st.get("empty") else "")
        )

    # ------------------------------------------------------------------ #
    def generate(self) -> None:
        if not self.session.samples:
            self.ws.message("没有数据可导出：请先加载图片并标注", 3000)
            return
        if not self.session.project_id:
            self.ws.message("未绑定项目，无法导出", 3000)
            return
        out = self._current_dir()
        self.ws.update_active_node_params(self._collect_params())
        self.session.flush_pending()
        api = get_api_client()
        try:
            if self._tool_id == "export_paddleocr":
                report = api.export_paddleocr(
                    project_id=self.session.project_id,
                    output_dir=out,
                    mode=self._mode(),
                    include_auto=self.chk_auto.isChecked(),
                    copy_images=self.chk_copy.isChecked(),
                )
            else:
                report = api.export_dataset(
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
                )
        except Exception as exc:  # noqa: BLE001
            self.log.appendPlainText(f"[错误] 写入失败：{exc}")
            self.ws.message(f"导出失败：{exc}", 4000)
            return

        report_dir = os.path.abspath(report.get("output_dir", "") or self._target_dir())
        self._last_output_dir = report_dir
        lines = [
            report.get("summary", ""),
            "",
            "生成产物：",
            f"  {report_dir}",
            "  ├─ validation.json · export_log.txt",
            "  ├─ manifest.json",
        ]
        if self._tool_id == "export_paddleocr":
            label_file = "label.txt" if self._mode() == "det" else "rec_gt.txt"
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
        if exported:
            self.ws.message(
                f"数据集已生成：{exported} 条 · {report.get('total_boxes', 0)} 标注 → {report_dir}",
                4000,
            )
        else:
            self.ws.message("未导出图片：没有可用的有效标注", 4000)
