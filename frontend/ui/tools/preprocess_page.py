"""传统预处理工具页（preprocess_*）—— 右侧参数表单 + 派生图预览。"""
from __future__ import annotations

import os
from typing import Optional

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client
from frontend.schema import Sample
from frontend.ui.common.fa_icons import fa_icon
from frontend.ui.common.schema_form import SchemaFormWidget
from frontend.ui.tools.image_canvas import ImageCanvas
from frontend.ui.tools.workbench import AnnotationWorkbench

_RUN_STYLE = """
QPushButton { background: #2563EB; color: #FFFFFF; border: none; border-radius: 8px;
  padding: 5px 14px; font-size: 12px; font-weight: 600; }
QPushButton:hover { background: #1D4ED8; }
QPushButton:pressed { background: #1E40AF; }
QPushButton:disabled { background: #BFDBFE; color: #FFFFFF; }
"""

_BTN = """
QPushButton { background: #FFFFFF; border: 1px solid #D5DDE9; border-radius: 8px;
  padding: 5px 12px; font-size: 12px; color: #334155; }
QPushButton:hover { background: #F8FAFC; border-color: #C3CEDF; color: #0F172A; }
QPushButton:disabled { color: #B6C2D2; background: #F8FAFC; border-color: #E9EEF5; }
"""

_STOP_BTN = """
QPushButton { background: #FFFFFF; color: #B91C1C; border: 1px solid #FECACA;
  border-radius: 8px; padding: 5px 12px; font-size: 12px; }
QPushButton:hover { background: #FEF2F2; border-color: #FCA5A5; }
QPushButton:disabled { color: #E2E8F0; border-color: #F1F5F9; background: #FFFFFF; }
"""


class PreprocessPage(AnnotationWorkbench):
    """预处理节点工作区。"""

    default_active_tool = "select"
    show_label_tab = False

    def __init__(self, ws, parent=None) -> None:
        super().__init__(ws, parent)
        self._node_id = ""
        self._tool_id = ""
        self._meta: dict = {}
        self._form: Optional[SchemaFormWidget] = None
        self._derived_sample_id: int = -1
        self._last_derived = ""
        self._task_id = None
        self._mock_interval = 0.0
        self._task_timer = QTimer(self)
        self._task_timer.setInterval(300)
        self._task_timer.timeout.connect(self._poll_task)
        self._build_content()
        self.populate_param_panel(self.param_body)
        self.refresh()

    def _build_content(self) -> None:
        lay = self.content_lay
        self.title = QLabel("传统预处理")
        self.title.setStyleSheet("font-size: 14px; font-weight: 700; color: #0F172A;")

        bar = QHBoxLayout()
        bar.setSpacing(8)
        bar.addWidget(self.title)
        self.branch_label = QLabel("分支：默认分支")
        self.branch_label.setStyleSheet(
            "font-size: 11px; color: #1D4ED8; background: #EFF6FF;"
            " border: 1px solid #BFDBFE; border-radius: 8px; padding: 2px 8px;"
        )
        bar.addWidget(self.branch_label)
        bar.addStretch()
        self.btn_run_chain = QPushButton("生成分支预处理链图")
        self.btn_run_chain.setIcon(fa_icon("layer-group", size=14))
        self.btn_run_chain.setStyleSheet(_BTN)
        self.btn_run_chain.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run_chain.setToolTip(
            "按当前分支流程中的全部预处理节点顺序生成链式派生图（按链哈希缓存复用）"
        )
        self.btn_run_chain.clicked.connect(self.run_branch_chain)
        bar.addWidget(self.btn_run_chain)
        self.btn_run_batch = QPushButton("整批生成分支链")
        self.btn_run_batch.setIcon(fa_icon("layer-group", size=14))
        self.btn_run_batch.setStyleSheet(_BTN)
        self.btn_run_batch.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run_batch.setToolTip(
            "在后台为项目全部样本生成当前分支预处理链派生图（支持进度/取消）"
        )
        self.btn_run_batch.clicked.connect(self.run_branch_batch)
        bar.addWidget(self.btn_run_batch)
        self.btn_stop_task = QPushButton("停止")
        self.btn_stop_task.setStyleSheet(_STOP_BTN)
        self.btn_stop_task.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop_task.setEnabled(False)
        self.btn_stop_task.clicked.connect(self._cancel_task)
        bar.addWidget(self.btn_stop_task)
        self.btn_run = QPushButton("生成预处理图")
        self.btn_run.setIcon(fa_icon("play", normal="#FFFFFF", active="#FFFFFF", on="#FFFFFF", size=14))
        self.btn_run.setStyleSheet(_RUN_STYLE)
        self.btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run.clicked.connect(self.run_preview)
        bar.addWidget(self.btn_run)
        lay.addLayout(bar)

        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.task_status_label = QLabel("就绪（整批预处理在后台执行）")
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
        lay.addLayout(status_row)

        self.canvas = ImageCanvas()
        self.set_canvas(self.canvas)
        lay.addWidget(self.canvas, 1)

    def populate_param_panel(self, tabs) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)

        self.sample_info = QLabel("尚无样本")
        self.sample_info.setWordWrap(True)
        self.sample_info.setStyleSheet(
            "font-size: 12px; color: #475569; background: #F8FAFC;"
            " border: 1px solid #E6EAF2; border-radius: 10px; padding: 9px;"
        )
        lay.addWidget(self.sample_info)

        self.desc_label = QLabel("选择左侧预处理节点查看参数")
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet("font-size: 12px; color: #64748B;")
        lay.addWidget(self.desc_label)

        self.form_host = QWidget()
        self.form_lay = QVBoxLayout(self.form_host)
        self.form_lay.setContentsMargins(0, 0, 0, 0)
        self.form_lay.setSpacing(6)
        lay.addWidget(self.form_host)

        self.btn_apply = QPushButton("应用预处理（生成派生图）")
        self.btn_apply.setIcon(fa_icon("wand-sparkles", normal="#FFFFFF", active="#FFFFFF", on="#FFFFFF", size=14))
        self.btn_apply.setStyleSheet(_RUN_STYLE)
        self.btn_apply.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_apply.clicked.connect(self.run_preview)
        lay.addWidget(self.btn_apply)

        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        self.result_label.setVisible(False)
        lay.addWidget(self.result_label)
        lay.addStretch()

        tabs.addTab(page, "预处理参数")

    def _set_result(self, text: str, ok: bool = True) -> None:
        self.result_label.setText(text)
        self.result_label.setVisible(bool(text))
        if not text:
            return
        if ok:
            self.result_label.setStyleSheet(
                "font-size: 11px; color: #047857; background: #ECFDF5;"
                " border: 1px solid #A7F3D0; border-radius: 10px; padding: 9px;"
            )
        else:
            self.result_label.setStyleSheet(
                "font-size: 11px; color: #B91C1C; background: #FEF2F2;"
                " border: 1px solid #FECACA; border-radius: 10px; padding: 9px;"
            )

    # ------------------------------------------------------------------ #
    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        self._meta = meta
        self.title.setText(meta.get("name", "传统预处理"))
        self.desc_label.setText(meta.get("description", ""))
        if self._form is not None:
            self._form.setParent(None)
            self._form.deleteLater()
        self._form = SchemaFormWidget(meta.get("params", []), params, self.form_host)
        self._form.params_changed.connect(self._on_params_changed)
        self.form_lay.addWidget(self._form)
        self._derived_sample_id = -1
        self._last_derived = ""
        self._set_result("")

    def _on_params_changed(self, values: dict) -> None:
        self.ws.update_active_node_params(values)

    def _current(self) -> Optional[Sample]:
        return self.session.current()

    def _branch_id(self) -> str:
        return str(getattr(self.session, "active_branch", "default") or "default")

    def _branch_name(self) -> str:
        fn = getattr(self.session, "branch_name", None)
        if callable(fn):
            try:
                return str(fn())
            except Exception:  # noqa: BLE001
                pass
        return "默认分支" if self._branch_id() == "default" else self._branch_id()

    # ------------------------------------------------------------------ #
    # 整批分支预处理任务（后台 + 进度 + 取消）
    # ------------------------------------------------------------------ #
    def _set_task_running(self, running: bool) -> None:
        self.btn_run_batch.setEnabled(not running)
        self.btn_stop_task.setEnabled(running and self._task_id is not None)

    def _set_task_status(self, text: str, color: str = "#475569", bold: bool = False) -> None:
        weight = "font-weight: 600;" if bold else ""
        self.task_status_label.setStyleSheet(f"font-size: 12px; color: {color}; {weight}")
        self.task_status_label.setText(text)

    def run_branch_batch(self) -> None:
        if self._task_id is not None:
            self.ws.message("已有预处理任务正在运行，请等待完成或先停止", 2500)
            return
        if not self.session.project_id:
            self.ws.message("未绑定项目或未选择预处理节点", 2500)
            return
        try:
            job = get_api_client().start_preprocess_task(
                int(self.session.project_id),
                branch_id=self._branch_id(),
                sample_ids=None,
                use_cache=True,
                mock_interval=float(self._mock_interval or 0.0),
            )
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"启动预处理任务失败：{exc}", 4000)
            return
        self._task_id = int((job or {}).get("id") or 0)
        self.task_progress.setValue(0)
        self.task_progress.setVisible(True)
        self._set_task_running(True)
        self._set_task_status(
            f"已提交预处理任务 #{self._task_id}（分支 {self._branch_name()}）…",
            "#2563EB", True,
        )
        self._task_timer.start()
        self._poll_task()

    def _poll_task(self) -> None:
        if self._task_id is None:
            self._task_timer.stop()
            return
        try:
            job = get_api_client().get_preprocess_task(self._task_id)
        except Exception as exc:  # noqa: BLE001
            self._task_timer.stop()
            self._task_id = None
            self._set_task_running(False)
            self._set_task_status(f"查询预处理任务失败：{exc}", "#DC2626", True)
            self.ws.message(f"查询预处理任务失败：{exc}", 4000)
            return
        status = str(job.get("status") or "")
        progress = int(round(float(job.get("progress") or 0.0) * 100))
        self.task_progress.setValue(max(0, min(100, progress)))
        if status in ("pending", "running"):
            if job.get("cancel_requested"):
                prefix = "正在取消预处理任务"
            elif status == "pending":
                prefix = "预处理排队中"
            else:
                prefix = "预处理中"
            self._set_task_status(
                f"{prefix}：{job.get('message') or ''}", "#2563EB", True
            )
            return
        self._task_timer.stop()
        job_id = self._task_id
        self._task_id = None
        self._set_task_running(False)
        res = job.get("result") or {}
        if status == "success":
            self.task_progress.setValue(100)
            text = (
                f"预处理完成：{res.get('processed', 0)}/{res.get('total', 0)} 张"
                f"（分支 {res.get('branch_id', self._branch_name())}，"
                f"缓存命中 {res.get('cached', 0)}）"
            )
            self._set_task_status(text, "#059669", True)
            self.ws.message(text, 3500)
            self._derived_sample_id = -1
            self.refresh()
            self._set_result(
                text + "\n预处理链：" + " → ".join(str(o) for o in (res.get("ops") or []))
            )
        elif status == "cancelled":
            self._set_task_status(f"预处理任务 #{job_id} 已取消", "#B45309", True)
            self.ws.message(
                f"预处理任务 #{job_id} 已取消：{job.get('message') or ''}", 3500
            )
        else:
            err = str(job.get("message") or "未知错误")
            self._set_task_status(f"预处理失败：{err}", "#DC2626", True)
            self.ws.message(f"预处理任务 #{job_id} 失败：{err}", 4500)

    def _cancel_task(self) -> None:
        if self._task_id is None:
            return
        job_id = self._task_id
        try:
            job = get_api_client().cancel_preprocess_task(job_id)
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"取消预处理任务失败：{exc}", 3500)
            return
        if str(job.get("status")) == "cancelled":
            self._poll_task()
        else:
            self.btn_stop_task.setEnabled(False)
            self._set_task_status(
                f"正在取消预处理任务 #{job_id}…（等待检查点停止）", "#B45309", True
            )
            self._poll_task()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._task_id is not None and not self._task_timer.isActive():
            self._task_timer.start()
            self._poll_task()

    def hideEvent(self, event) -> None:
        self._task_timer.stop()
        super().hideEvent(event)

    def run_branch_chain(self) -> None:
        sample = self._current()
        if sample is None or not sample.db_id:
            self.ws.message("请先在底部样本条中选择一张图片", 2500)
            return
        if not self.session.project_id:
            self.ws.message("未绑定项目", 2500)
            return
        try:
            report = get_api_client().preprocess_branch(
                self.session.project_id,
                branch_id=self._branch_id(),
                sample_ids=[sample.db_id],
                use_cache=True,
            )
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"分支预处理失败：{exc}", 4000)
            self._set_result(f"失败：{exc}", ok=False)
            return
        results = report.get("results") or []
        ops = report.get("ops") or []
        if not ops:
            self.ws.message("当前分支流程中未配置预处理节点", 3000)
            self._set_result("当前分支没有预处理节点", ok=False)
            return
        if not results:
            self.ws.message("预处理未产生结果（图片可能不存在）", 3000)
            return
        r = results[0]
        derived = r.get("derived_path", "")
        if derived and os.path.isfile(derived):
            self.canvas.set_image_path(derived)
            self._derived_sample_id = sample.db_id
            self._last_derived = derived
            cached = "缓存命中" if r.get("cached") else "新生成"
            chain = " → ".join(str(o) for o in ops)
            self._set_result(
                f"分支「{self._branch_name()}」预处理链（{cached} · {r.get('chain_hash', '')}）\n"
                f"{chain}\n结果图：{r.get('width')}×{r.get('height')}\n{derived}"
            )
            self.ws.message(f"分支预处理完成：{os.path.basename(derived)}（{cached}）", 3000)
        else:
            self.ws.message("预处理结果文件不存在", 3000)

    def run_preview(self) -> None:
        sample = self._current()
        if sample is None:
            self.ws.message("请先在底部样本条中选择一张图片", 2500)
            return
        if not self.session.project_id or not self._tool_id:
            self.ws.message("未绑定项目或未选择预处理节点", 2500)
            return
        params = self._form.values() if self._form is not None else {}
        self.ws.update_active_node_params(params)
        try:
            report = get_api_client().preprocess_run(
                self.session.project_id, self._tool_id, params, [sample.db_id],
                branch_id=self._branch_id(),
            )
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"预处理失败：{exc}", 4000)
            self._set_result(f"失败：{exc}", ok=False)
            return
        results = report.get("results") or []
        if not results:
            self.ws.message("预处理未产生结果（图片可能不存在）", 3000)
            return
        r = results[0]
        derived = r.get("derived_path", "")
        if derived and os.path.isfile(derived):
            self.canvas.set_image_path(derived)
            self._derived_sample_id = sample.db_id
            self._last_derived = derived
            self._set_result(
                f"派生图：{r.get('width')}×{r.get('height')}\n{derived}"
            )
            self.ws.message(f"预处理完成：{os.path.basename(derived)}", 3000)
        else:
            self.ws.message("预处理结果文件不存在", 3000)

    def refresh(self) -> None:
        super().refresh()
        if hasattr(self, "branch_label"):
            self.branch_label.setText(f"分支：{self._branch_name()}")
        sample = self._current()
        if sample is None:
            self.canvas.set_image_path("")
            self.sample_info.setText("尚无样本\n请先加载图片文件夹并选择一个样本")
            return
        self.sample_info.setText(
            f"{sample.name}（{sample.width}×{sample.height}）"
        )
        if self._derived_sample_id != sample.db_id:
            self.canvas.set_image_path(sample.path)
            self._set_result("")
