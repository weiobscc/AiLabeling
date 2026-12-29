"""模型下载中心对话框：魔搭 ModelScope / HuggingFace / 镜像 / 官方直链一键下载。

模型统一保存到 backend/model_zoo/<category>/，下载任务由后端后台线程执行，
对话框轮询任务进度并支持取消、重新选择来源与删除本地模型。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client
from frontend.ui.common.fa_icons import fa_icon
from frontend.ui.theme import TEXT, TEXT_MUTED

_FALLBACK_SOURCES = [
    {"id": "modelscope", "label": "魔搭 ModelScope"},
    {"id": "huggingface", "label": "HuggingFace"},
    {"id": "hf_mirror", "label": "HuggingFace 镜像"},
    {"id": "url", "label": "官方直链"},
]

_FALLBACK_MODELS: List[Dict[str, Any]] = [
    {
        "id": "sam2_tiny", "category": "sam", "label": "SAM 2.1 Tiny",
        "filename": "sam2.1_hiera_tiny.pt",
        "description": "极速轻量权重，适合 CPU / 低显存交互分割",
        "size_hint": "约 150 MB", "default_source": "modelscope",
        "sources": {
            "modelscope": {"repo": "yatengLG/ISAT_with_segment_anything_checkpoints",
                           "file": "checkpoints/sam2.1_hiera_tiny.pt"},
            "huggingface": {"repo": "facebook/sam2.1-hiera-tiny",
                            "file": "sam2.1_hiera_tiny.pt"},
            "hf_mirror": {"repo": "facebook/sam2.1-hiera-tiny",
                          "file": "sam2.1_hiera_tiny.pt"},
            "url": {"url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"},
        },
    },
    {
        "id": "sam2_small", "category": "sam", "label": "SAM 2.1 Small",
        "filename": "sam2.1_hiera_small.pt",
        "description": "速度与精度均衡",
        "size_hint": "约 185 MB", "default_source": "modelscope",
        "sources": {
            "modelscope": {"repo": "yatengLG/ISAT_with_segment_anything_checkpoints",
                           "file": "checkpoints/sam2.1_hiera_small.pt"},
            "huggingface": {"repo": "facebook/sam2.1-hiera-small",
                            "file": "sam2.1_hiera_small.pt"},
            "hf_mirror": {"repo": "facebook/sam2.1-hiera-small",
                          "file": "sam2.1_hiera_small.pt"},
            "url": {"url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"},
        },
    },
    {
        "id": "sam2_base_plus", "category": "sam", "label": "SAM 2.1 Base+",
        "filename": "sam2.1_hiera_base_plus.pt",
        "description": "更高精度，适合复杂轮廓",
        "size_hint": "约 325 MB", "default_source": "modelscope",
        "sources": {
            "modelscope": {"repo": "yatengLG/ISAT_with_segment_anything_checkpoints",
                           "file": "checkpoints/sam2.1_hiera_base_plus.pt"},
            "huggingface": {"repo": "facebook/sam2.1-hiera-base-plus",
                            "file": "sam2.1_hiera_base_plus.pt"},
            "hf_mirror": {"repo": "facebook/sam2.1-hiera-base-plus",
                          "file": "sam2.1_hiera_base_plus.pt"},
            "url": {"url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt"},
        },
    },
    {
        "id": "sam2_large", "category": "sam", "label": "SAM 2.1 Large",
        "filename": "sam2.1_hiera_large.pt",
        "description": "最高精度，显存与磁盘占用较大",
        "size_hint": "约 900 MB", "default_source": "modelscope",
        "sources": {
            "modelscope": {"repo": "yatengLG/ISAT_with_segment_anything_checkpoints",
                           "file": "checkpoints/sam2.1_hiera_large.pt"},
            "huggingface": {"repo": "facebook/sam2.1-hiera-large",
                            "file": "sam2.1_hiera_large.pt"},
            "hf_mirror": {"repo": "facebook/sam2.1-hiera-large",
                          "file": "sam2.1_hiera_large.pt"},
            "url": {"url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"},
        },
    },
]

_ACTIVE = ("pending", "running", "cancelling")

_STYLE = """
QDialog { background: #F8FAFC; }
QFrame#card { background: #FFFFFF; border: 1px solid #E6EAF2; border-radius: 14px; }
QListWidget#modelList { border: 1px solid #E6EAF2; border-radius: 10px;
  background: #FFFFFF; outline: none; padding: 3px; font-size: 12px; color: #334155; }
QListWidget#modelList::item { padding: 7px 9px; border-radius: 7px; margin: 1px 0; }
QListWidget#modelList::item:hover { background: #F8FAFC; }
QListWidget#modelList::item:selected { background: #EFF6FF; color: #1D4ED8; }
QLineEdit, QComboBox { border: 1px solid #D5DDE9; border-radius: 8px; padding: 5px 9px;
  font-size: 12px; background: #FFFFFF; color: #0F172A; min-height: 18px; }
QLineEdit:focus, QComboBox:focus { border-color: #60A5FA; }
QProgressBar { border: 1px solid #E2E8F0; border-radius: 7px; background: #F1F5F9;
  text-align: center; font-size: 11px; color: #334155; min-height: 18px; }
QProgressBar::chunk { background: #2563EB; border-radius: 6px; }
QPushButton#ghost { background: #FFFFFF; border: 1px solid #D5DDE9; border-radius: 8px;
  padding: 5px 12px; font-size: 12px; color: #334155; }
QPushButton#ghost:hover { background: #F8FAFC; border-color: #C3CEDF; color: #0F172A; }
QPushButton#ghost:disabled { color: #B6C2D2; background: #F8FAFC; border-color: #E9EEF5; }
QPushButton#danger { background: #FFFFFF; color: #B91C1C; border: 1px solid #FECACA;
  border-radius: 8px; padding: 5px 12px; font-size: 12px; }
QPushButton#danger:hover { background: #FEF2F2; border-color: #FCA5A5; }
QPushButton#danger:disabled { color: #E2E8F0; border-color: #F1F5F9; }
QPushButton#primary { background: #2563EB; color: #FFFFFF; border: none;
  border-radius: 8px; padding: 6px 16px; font-size: 12px; font-weight: 600; }
QPushButton#primary:hover { background: #1D4ED8; }
QPushButton#primary:disabled { background: #BFDBFE; color: #FFFFFF; }
"""


def _fmt_size(num: int) -> str:
    value = float(num or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} GB"


class ModelDownloadDialog(QDialog):
    """模型下载与本地模型管理对话框。"""

    model_downloaded = pyqtSignal(str, str)  # model_id, target path

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        preselect_model: str = "",
        api=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("模型下载")
        self.resize(680, 600)
        self.setStyleSheet(_STYLE)
        self._api = api or get_api_client()
        self._catalog: Dict[str, Any] = {}
        self._models: List[Dict[str, Any]] = []
        self._sources: List[Dict[str, str]] = []
        self._job: Optional[Dict[str, Any]] = None
        self._preselect = preselect_model or ""
        self._timer = QTimer(self)
        self._timer.setInterval(350)
        self._timer.timeout.connect(self._poll_job)
        self._build_ui()
        self._refresh_catalog()
        self._resume_active_download()

    # ------------------------------------------------------------------ #
    # UI
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        title = QLabel("模型下载中心")
        title.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {TEXT};")
        root.addWidget(title)
        tip = QLabel(
            "模型统一保存到 backend/model_zoo/<分类>/；支持魔搭 ModelScope、"
            "HuggingFace、镜像站与官方直链，下载完成后自动出现在本地模型目录。"
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(f"font-size: 11px; color: {TEXT_MUTED};")
        root.addWidget(tip)

        src_row = QHBoxLayout()
        src_row.setSpacing(8)
        src_lbl = QLabel("下载源：")
        src_lbl.setStyleSheet(f"font-size: 12px; color: {TEXT};")
        src_row.addWidget(src_lbl)
        self.source_combo = QComboBox()
        self.source_combo.setMinimumWidth(180)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        src_row.addWidget(self.source_combo)
        src_row.addStretch()
        self.overwrite_chk = QCheckBox("已存在时覆盖")
        self.overwrite_chk.setStyleSheet(f"font-size: 12px; color: {TEXT};")
        src_row.addWidget(self.overwrite_chk)
        root.addLayout(src_row)

        self.model_list = QListWidget()
        self.model_list.setObjectName("modelList")
        self.model_list.setMinimumHeight(150)
        self.model_list.currentRowChanged.connect(self._on_model_changed)
        root.addWidget(self.model_list, 1)

        self.detail_label = QLabel("")
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet(
            "font-size: 11px; color: #475569; background: #F8FAFC;"
            " border: 1px solid #EEF2F7; border-radius: 8px; padding: 8px;"
        )
        root.addWidget(self.detail_label)

        self.form_host = QWidget()
        form = QFormLayout(self.form_host)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(7)
        self.repo_edit = QLineEdit()
        self.repo_edit.setPlaceholderText("仓库 ID，如 ybelkada/segment-anything")
        form.addRow("仓库 ID：", self.repo_edit)
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("仓库内文件路径，如 sam2.1_hiera_tiny.pt")
        form.addRow("文件路径：", self.file_edit)
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("https://... 模型直链")
        form.addRow("下载 URL：", self.url_edit)
        root.addWidget(self.form_host)
        for i in range(form.rowCount()):
            lbl = form.itemAt(i, QFormLayout.ItemRole.LabelRole)
            if lbl is not None and lbl.widget() is not None:
                lbl.widget().setStyleSheet(f"font-size: 12px; color: {TEXT};")
        self._form = form

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        self.status_label = QLabel("就绪")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("font-size: 11px; color: #64748B;")
        root.addWidget(self.status_label)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.btn_download = QPushButton("一键下载")
        self.btn_download.setObjectName("primary")
        self.btn_download.setIcon(
            fa_icon("download", normal="#FFFFFF", active="#FFFFFF", on="#FFFFFF", size=14)
        )
        self.btn_download.setIconSize(QSize(14, 14))
        self.btn_download.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_download.clicked.connect(self._on_download)
        actions.addWidget(self.btn_download)

        self.btn_cancel = QPushButton("取消下载")
        self.btn_cancel.setObjectName("ghost")
        self.btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel)
        actions.addWidget(self.btn_cancel)

        self.btn_delete = QPushButton("删除本地模型")
        self.btn_delete.setObjectName("danger")
        self.btn_delete.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete.setEnabled(False)
        self.btn_delete.clicked.connect(self._on_delete)
        actions.addWidget(self.btn_delete)

        actions.addStretch()
        self.btn_refresh = QPushButton("刷新")
        self.btn_refresh.setObjectName("ghost")
        self.btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh.clicked.connect(self._refresh_catalog)
        actions.addWidget(self.btn_refresh)
        self.btn_close = QPushButton("关闭")
        self.btn_close.setObjectName("ghost")
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.clicked.connect(self.close)
        actions.addWidget(self.btn_close)
        root.addLayout(actions)

    # ------------------------------------------------------------------ #
    # 目录与选择
    # ------------------------------------------------------------------ #
    def _refresh_catalog(self, *_args) -> None:
        selected_id = self._selected_model_id() or self._preselect
        data: Dict[str, Any] = {}
        try:
            data = self._api.get_model_catalog() or {}
        except Exception:  # noqa: BLE001
            data = {}
        models = data.get("models") or _FALLBACK_MODELS
        sources = data.get("sources") or _FALLBACK_SOURCES
        root_dir = str(data.get("model_root") or "backend/model_zoo")
        self._models = [dict(m) for m in models]
        self._sources = [dict(s) for s in sources]
        self._catalog = data

        self.source_combo.blockSignals(True)
        current_src = self.source_combo.currentData()
        self.source_combo.clear()
        for src in self._sources:
            self.source_combo.addItem(str(src.get("label") or src.get("id")), src.get("id"))
        if current_src:
            idx = self.source_combo.findData(current_src)
            if idx >= 0:
                self.source_combo.setCurrentIndex(idx)
        self.source_combo.blockSignals(False)

        self.model_list.blockSignals(True)
        self.model_list.clear()
        target_row = 0
        for i, m in enumerate(self._models):
            status = "已下载" if m.get("installed") else "未下载"
            size_hint = m.get("size_hint") or ""
            text = f"{m.get('category', '').upper()} · {m.get('label', m.get('id'))}"
            if size_hint:
                text += f"　{size_hint}"
            text += f"　[{status}]"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, m.get("id"))
            item.setSizeHint(QSize(0, 34))
            item.setToolTip(
                f"{m.get('description', '')}\n本地路径：{m.get('path', '')}\n"
                f"目录：{root_dir}"
            )
            self.model_list.addItem(item)
            if m.get("id") == selected_id:
                target_row = i
        self.model_list.blockSignals(False)
        if self._models:
            self.model_list.setCurrentRow(target_row)
        self._on_model_changed()
        self._on_source_changed()
        self._update_buttons()

    def _selected_model(self) -> Optional[Dict[str, Any]]:
        row = self.model_list.currentRow()
        if 0 <= row < len(self._models):
            return self._models[row]
        return None

    def _selected_model_id(self) -> str:
        m = self._selected_model()
        return str(m.get("id") or "") if m else ""

    def select_model(self, model_id: str) -> bool:
        for i in range(self.model_list.count()):
            item = self.model_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == model_id:
                self.model_list.setCurrentRow(i)
                return True
        return False

    def _on_model_changed(self, *_args) -> None:
        m = self._selected_model()
        if m is None:
            self.detail_label.setText("没有可用模型")
            self._update_buttons()
            return
        status = "已下载" if m.get("installed") else "未下载"
        self.detail_label.setText(
            f"{m.get('description', '')}\n"
            f"本地文件：{m.get('category', '')}/{m.get('filename', '')}　·　状态：{status}"
            f"\n路径：{m.get('path', '')}"
        )
        self._prefill_fields(m)

    def _on_source_changed(self, *_args) -> None:
        src = str(self.source_combo.currentData() or "modelscope")
        is_url = src == "url"
        self._show_form_row(2, is_url)   # URL
        self._show_form_row(0, not is_url)
        self._show_form_row(1, not is_url)
        self._prefill_fields(self._selected_model())

    def _show_form_row(self, row: int, visible: bool) -> None:
        for role in (QFormLayout.ItemRole.LabelRole, QFormLayout.ItemRole.FieldRole):
            item = self._form.itemAt(row, role)
            if item is not None and item.widget() is not None:
                item.widget().setVisible(bool(visible))

    def _prefill_fields(self, model: Optional[Dict[str, Any]]) -> None:
        if model is None:
            return
        src = str(self.source_combo.currentData() or "modelscope")
        cfg = (model.get("sources") or {}).get(src) or {}
        if src == "url":
            self.url_edit.setText(str(cfg.get("url") or ""))
        else:
            self.repo_edit.setText(str(cfg.get("repo") or ""))
            self.file_edit.setText(str(cfg.get("file") or ""))

    # ------------------------------------------------------------------ #
    # 下载 / 取消 / 轮询 / 删除
    # ------------------------------------------------------------------ #
    def _job_active(self) -> bool:
        return bool(self._job and self._job.get("status") in _ACTIVE)

    def _update_buttons(self) -> None:
        active = self._job_active()
        m = self._selected_model()
        self.btn_download.setEnabled(bool(m) and not active)
        self.btn_cancel.setEnabled(active)
        self.btn_delete.setEnabled(bool(m and m.get("installed")) and not active)

    def _build_payload(self) -> Dict[str, Any]:
        m = self._selected_model()
        if m is None:
            raise ValueError("请先选择要下载的模型")
        src = str(self.source_combo.currentData() or "modelscope")
        payload: Dict[str, Any] = {
            "model_id": m.get("id", ""),
            "source": src,
            "category": m.get("category", "sam"),
            "filename": m.get("filename", ""),
            "overwrite": bool(self.overwrite_chk.isChecked()),
        }
        if src == "url":
            payload["url"] = self.url_edit.text().strip()
        else:
            payload["repo"] = self.repo_edit.text().strip()
            payload["file"] = self.file_edit.text().strip()
        return payload

    @staticmethod
    def _error_text(exc: Exception) -> str:
        resp = getattr(exc, "response", None)
        if resp is not None:
            try:
                data = resp.json()
                if isinstance(data, dict) and data.get("detail"):
                    return str(data["detail"])
            except Exception:  # noqa: BLE001
                pass
            text = getattr(resp, "text", "")
            if text:
                return text[:300]
        return str(exc)

    def _on_download(self) -> None:
        if self._job_active():
            return
        try:
            payload = self._build_payload()
        except ValueError as exc:
            self._set_status(str(exc), error=True)
            return
        self._set_status("正在启动下载…")
        try:
            job = self._api.start_model_download(payload) or {}
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"下载失败：{self._error_text(exc)}", error=True)
            return
        self._job = job
        self._apply_job(job)
        if self._job_active():
            self._timer.start()
        elif job.get("status") == "success":
            self._on_job_finished(job)

    def _on_cancel(self) -> None:
        job = self._job or {}
        job_id = str(job.get("job_id") or "")
        if not job_id:
            return
        try:
            updated = self._api.cancel_model_download(job_id) or {}
            self._job = updated
            self._apply_job(updated)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"取消失败：{self._error_text(exc)}", error=True)

    def _poll_job(self) -> None:
        job_id = str((self._job or {}).get("job_id") or "")
        if not job_id:
            self._timer.stop()
            return
        try:
            job = self._api.get_model_download(job_id) or {}
        except Exception as exc:  # noqa: BLE001
            self._timer.stop()
            self._set_status(f"查询进度失败：{exc}", error=True)
            self._update_buttons()
            return
        self._job = job
        self._apply_job(job)
        if not self._job_active():
            self._timer.stop()
            if job.get("status") == "success":
                self._on_job_finished(job)

    def _apply_job(self, job: Dict[str, Any]) -> None:
        status = str(job.get("status") or "")
        progress = float(job.get("progress") or 0.0)
        downloaded = int(job.get("downloaded") or 0)
        total = int(job.get("total") or 0)
        if status == "success":
            self.progress_bar.setValue(100)
        else:
            self.progress_bar.setValue(max(0, min(100, int(progress))))
        if status in ("pending", "running", "cancelling"):
            if total > 0:
                text = (
                    f"{job.get('message') or '下载中'}：{_fmt_size(downloaded)} / "
                    f"{_fmt_size(total)}（{progress:.1f}%）"
                )
            else:
                text = f"{job.get('message') or '下载中'}：已下载 {_fmt_size(downloaded)}"
            if status == "cancelling":
                text = "正在取消…"
            self._set_status(text)
        elif status == "success":
            self._set_status(f"下载完成：{job.get('target', '')}")
        elif status == "failed":
            self._set_status(f"下载失败：{job.get('error') or job.get('message')}", error=True)
        elif status == "cancelled":
            self._set_status("已取消下载")
        self._update_buttons()

    def _on_job_finished(self, job: Dict[str, Any]) -> None:
        model_id = str(job.get("model_id") or (self._job or {}).get("model_id") or "")
        target = str(job.get("target") or "")
        self._preselect = model_id
        self._refresh_catalog()
        if model_id:
            self.select_model(model_id)
        self._update_buttons()
        if model_id or target:
            self.model_downloaded.emit(model_id, target)

    def _resume_active_download(self) -> None:
        try:
            jobs = self._api.list_model_downloads(20) or []
        except Exception:  # noqa: BLE001
            return
        if not isinstance(jobs, list):
            return
        active = next((j for j in jobs if j.get("status") in _ACTIVE), None)
        if active is not None:
            self._job = active
            self._apply_job(active)
            self._timer.start()
            if active.get("model_id"):
                self.select_model(str(active.get("model_id")))

    def _on_delete(self) -> None:
        m = self._selected_model()
        if m is None or not m.get("installed"):
            return
        ret = QMessageBox.question(
            self,
            "删除本地模型",
            f"确定删除本地模型文件？\n{m.get('path', '')}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ret != QMessageBox.StandardButton.Yes:
            return
        try:
            self._api.delete_model_file(str(m.get("category") or ""), str(m.get("filename") or ""))
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"删除失败：{self._error_text(exc)}", error=True)
            return
        self._set_status(f"已删除本地模型：{m.get('filename', '')}")
        self._refresh_catalog()

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status_label.setStyleSheet(
            f"font-size: 11px; color: {'#DC2626' if error else '#64748B'};"
        )
        self.status_label.setText(text)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        super().closeEvent(event)
