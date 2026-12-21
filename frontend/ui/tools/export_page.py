"""导出数据集工具页 —— YOLO 检测 / PaddleOCR 检测与识别格式，输出到项目目录。"""
from __future__ import annotations

import os

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client

_FRONTEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DEFAULT_OUT = os.path.join(_FRONTEND_ROOT, "yolo_dataset")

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
        opt.addWidget(self.chk_auto)
        opt.addWidget(self.chk_copy)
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
        self.mode_combo.currentIndexChanged.connect(self._on_option_changed)
        self.btn_preview.clicked.connect(self.refresh)
        self.btn_browse.clicked.connect(self._browse)
        self.btn_generate.clicked.connect(self.generate)
        self.btn_open.clicked.connect(self._open_output)

    # ------------------------------------------------------------------ #
    def _mode(self) -> str:
        data = self.mode_combo.currentData()
        return data or "det"

    def _default_dir(self) -> str:
        root = getattr(self.session, "root_dir", "") or ""
        if self._tool_id == "export_paddleocr":
            name = f"paddleocr_{self._mode()}"
        else:
            name = "yolo_dataset"
        if root:
            return os.path.join(root, "datasets", name)
        return _DEFAULT_OUT

    def _update_dir_display(self) -> None:
        if not self._manual_dir:
            self.dir_edit.setText(self._default_dir())

    def _current_dir(self) -> str:
        text = self.dir_edit.text().strip()
        return text or self._default_dir()

    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        self._meta = meta
        self._loading = True
        try:
            is_ocr = tool_id == "export_paddleocr"
            for w in (self.mode_label, self.mode_combo):
                w.setVisible(is_ocr)
            if is_ocr:
                self.title.setText(f"{meta.get('name', '导出OCR数据集')} · PaddleOCR")
                idx = self.mode_combo.findData(params.get("mode", "det"))
                if idx >= 0:
                    self.mode_combo.setCurrentIndex(idx)
            else:
                self.title.setText(f"{meta.get('name', '生成数据集')} · YOLO 检测格式导出")
            self.chk_auto.setChecked(bool(params.get("include_auto", False)))
            self.chk_copy.setChecked(bool(params.get("copy_images", True)))
            out = str(params.get("output_dir") or "").strip()
            self._manual_dir = bool(out)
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
        return params

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择数据集输出目录", self._current_dir())
        if folder:
            self._manual_dir = True
            self.dir_edit.setText(folder)
            self.ws.update_active_node_params(self._collect_params())
            self.refresh()

    def _open_output(self) -> None:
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
        if self._tool_id == "export_paddleocr":
            ocr_anns = 0
            images = 0
            texts = 0
            for sm in s.samples:
                cnt = sum(
                    1 for a in sm.annotations
                    if a.type in ("ocr_quad", "poly", "rect")
                    and (inc or not a.is_auto)
                )
                if cnt:
                    images += 1
                    ocr_anns += cnt
                    texts += sum(1 for a in sm.annotations if a.text)
            src = "人工 + AI" if inc else "仅人工真值"
            self.preview_label.setText(
                f"来源：{src}　样本 {len(s.samples)} 张\n"
                f"将导出 OCR 模式 {self._mode()}：{images} 张图 · {ocr_anns} 个文本框"
                f"（含文本 {texts} 条）\n输出：{self._current_dir()}"
            )
            return
        try:
            api = get_api_client()
            st = api.preview_export(s.project_id, include_auto=inc)
        except Exception:
            st = {"images": 0, "boxes": 0, "classes": 0, "empty": 0, "no_size": 0}
        src = "人工 + AI" if inc else "仅人工真值"
        no_manual = sum(1 for sm in s.samples if sm.manual_annotations())
        self.preview_label.setText(
            f"来源：{src}　样本 {len(s.samples)} 张 · 人工已标注 {no_manual} 张\n"
            f"将导出：{st['images']} 张图 · {st['boxes']} 个框 · "
            f"{st['classes']} 个类别\n输出：{self._current_dir()}"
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
                report = api.export_yolo(
                    project_id=self.session.project_id,
                    output_dir=out,
                    include_auto=self.chk_auto.isChecked(),
                    copy_images=self.chk_copy.isChecked(),
                )
        except Exception as exc:  # noqa: BLE001
            self.log.appendPlainText(f"[错误] 写入失败：{exc}")
            self.ws.message(f"导出失败：{exc}", 4000)
            return

        lines = [
            report.get("summary", ""),
            "",
            "生成产物：",
            f"  {os.path.abspath(report.get('output_dir', out))}",
            "  ├─ manifest.json",
        ]
        if self._tool_id == "export_paddleocr":
            label_file = "label.txt" if self._mode() == "det" else "rec_gt.txt"
            lines.append(f"  ├─ {label_file}")
            lines.append("  └─ images/*")
        else:
            lines.append("  ├─ data.yaml / classes.txt")
            lines.append("  ├─ labels/*.txt")
            lines.append("  └─ images/*" if report.get("copied_images") else "  └─ images 未复制")
        exported = report.get("exported_images", 0)
        if exported == 0:
            lines.append("")
            lines.append("⚠ 没有任何包含有效标注的图片被导出（请先标注，或勾选包含 AI 预标注）。")
        self.log.setPlainText("\n".join(lines))
        if exported:
            self.ws.message(
                f"数据集已生成：{exported} 条 · {report.get('total_boxes', 0)} 标注 → {out}",
                4000,
            )
        else:
            self.ws.message("未导出图片：没有可用的有效标注", 4000)
