"""模型推理页（model_infer，当前 Mock 引擎），基于工作台基类。

    - 统一承载所有模型推理任务：下拉选择任务（目标检测 / 实例分割 / 旋转框 /
      姿态关键点 / 图像分类 / OCR文本识别）与对应模型
    - 对单张 / 全部样本运行推理，结果写入 ``auto:model_infer:<node_id>:<task>:mock``
      标注（红色叠加显示）
    - 只覆盖本节点自己的 auto 结果，不动人工标注
    - Mock 输出类型随所选任务变化（rect / poly / obb / keypoint / cls / ocr_quad）

Mock 结果基于图像路径 + 模型名 + 任务做确定性生成：重跑同一张图结果一致，
便于演示「模型预测 + 人工标注」并存而不会因重跑漂移。
"""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client
from frontend.tools_registry import get_tool, inference_catalog
from frontend.schema import Sample
from frontend.ui.common.fa_icons import fa_icon
from frontend.ui.tools.image_canvas import ImageCanvas
from frontend.ui.tools.view_common import build_overlays, sample_summary
from frontend.ui.tools.workbench import AnnotationWorkbench

_BTN = """
QPushButton { background: #FFFFFF; border: 1px solid #D5DDE9; border-radius: 8px;
  padding: 5px 12px; font-size: 12px; color: #334155; }
QPushButton:hover { background: #F8FAFC; border-color: #C3CEDF; color: #0F172A; }
QPushButton:pressed { background: #F1F5F9; }
QPushButton:disabled { color: #B6C2D2; background: #F8FAFC; border-color: #E9EEF5; }
"""

_RUN_BTN = """
QPushButton { background: #2563EB; color: #FFFFFF; border: none; border-radius: 8px;
  padding: 5px 14px; font-size: 12px; font-weight: 600; }
QPushButton:hover { background: #1D4ED8; }
QPushButton:pressed { background: #1E40AF; }
QPushButton:disabled { background: #BFDBFE; color: #FFFFFF; }
"""

_SOFT_BTN = """
QPushButton { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE;
  border-radius: 8px; padding: 5px 14px; font-size: 12px; font-weight: 600; }
QPushButton:hover { background: #DBEAFE; border-color: #93C5FD; }
QPushButton:pressed { background: #BFDBFE; }
QPushButton:disabled { background: #F1F5F9; color: #94A3B8; border-color: #E2E8F0; }
"""

_STOP_BTN = """
QPushButton { background: #FFFFFF; color: #B91C1C; border: 1px solid #FECACA;
  border-radius: 8px; padding: 5px 12px; font-size: 12px; }
QPushButton:hover { background: #FEF2F2; border-color: #FCA5A5; }
QPushButton:disabled { color: #E2E8F0; border-color: #F1F5F9; background: #FFFFFF; }
"""


class DetectPage(AnnotationWorkbench):
    """统一模型推理页（仅负责运行/查看/清除 AI 结果，人工标注统一在人工标注页）。"""

    enabled_tool_ids = frozenset({"select"})
    default_active_tool = "select"

    def __init__(self, ws, parent=None) -> None:
        super().__init__(ws, parent)
        self._node_id = ""
        self._tool_id = "model_infer"
        self._auto_prefix = "auto:model_infer:default:"
        self._loading_node = False
        self._meta = get_tool(self._tool_id)
        self._catalog = self._meta.get("model_catalog") or inference_catalog()
        self._task_id: Optional[int] = None
        self._task_sample_ids: list = []
        self._mock_interval = 0.0
        self._task_timer = QTimer(self)
        self._task_timer.setInterval(300)
        self._task_timer.timeout.connect(self._poll_task)
        self._build_content()
        self.populate_param_panel(self.param_body)
        self.refresh()

    # ------------------------------------------------------------------ #
    # 中央内容
    # ------------------------------------------------------------------ #
    def _build_content(self) -> None:
        lay = self.content_lay
        self._loading_node = True
        try:
            self.title = QLabel("模型推理（Mock 引擎 · 数据流演示）")
            self.title.setStyleSheet(
                "font-size: 14px; font-weight: 700; color: #0F172A;"
            )
            self.title.setToolTip(
                "统一模型推理预标注（当前 Mock）：按任务与模型生成候选标注供人工参考/修改"
            )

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
            _lbl = "font-size: 12px; color: #475569;"

            bar.addWidget(self._field_label("任务：", _lbl))
            self.task_combo = QComboBox()
            self.task_combo.setMinimumWidth(110)
            self._populate_tasks()
            bar.addWidget(self.task_combo)

            bar.addWidget(self._field_label("模型：", _lbl))
            self.model_combo = QComboBox()
            self.model_combo.setMinimumWidth(120)
            self.model_combo.setEditable(True)
            self.model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            self.model_combo.setToolTip(
                "可选择预训练模型，或直接输入 backend/model_zoo/yolo/ 下的本地权重文件名/路径"
            )
            self._populate_models(self._task_key())
            bar.addWidget(self.model_combo)

            bar.addWidget(self._field_label("引擎：", _lbl))
            self.engine_combo = QComboBox()
            self.engine_combo.setMinimumWidth(130)
            self.engine_combo.addItem("自动（真实优先）", "auto")
            self.engine_combo.addItem("Mock（演示）", "mock")
            self.engine_combo.setToolTip(
                "自动：YOLO/PaddleOCR 环境与权重可用时使用真实模型，否则提示并回退 Mock；"
                "Mock：强制演示输出"
            )
            bar.addWidget(self.engine_combo)

            bar.addWidget(self._field_label("置信度：", _lbl))
            self.conf_spin = QDoubleSpinBox()
            self.conf_spin.setRange(0.0, 0.99)
            self.conf_spin.setSingleStep(0.05)
            self.conf_spin.setValue(0.45)
            bar.addWidget(self.conf_spin)

            bar.addWidget(self._field_label("IoU：", _lbl))
            self.iou_spin = QDoubleSpinBox()
            self.iou_spin.setRange(0.0, 0.99)
            self.iou_spin.setSingleStep(0.05)
            self.iou_spin.setValue(0.5)
            bar.addWidget(self.iou_spin)
            lay.addLayout(bar)

            # 动作条
            actions = QHBoxLayout()
            actions.setSpacing(8)
            self.btn_one = QPushButton("推理当前图")
            self.btn_all = QPushButton("推理全部图片")
            self.btn_clear = QPushButton("清除本节点结果")
            self.btn_cancel = QPushButton("停止推理")
            self.btn_one.setStyleSheet(_RUN_BTN)
            self.btn_one.setIcon(fa_icon("scan-search", normal="#FFFFFF", active="#FFFFFF", on="#FFFFFF", size=14))
            self.btn_all.setStyleSheet(_SOFT_BTN)
            self.btn_all.setIcon(fa_icon("play", normal="#1D4ED8", active="#1E40AF", on="#1D4ED8", size=14))
            self.btn_clear.setStyleSheet(_BTN)
            self.btn_clear.setIcon(fa_icon("trash", size=14))
            self.btn_cancel.setStyleSheet(_STOP_BTN)
            self.btn_cancel.setIcon(fa_icon("circle-stop", normal="#DC2626", active="#B91C1C", size=14))
            self.btn_cancel.setToolTip("取消当前推理任务（在样本检查点停止，已完成样本的结果保留）")
            self.btn_cancel.setEnabled(False)
            for b in (self.btn_one, self.btn_all, self.btn_clear, self.btn_cancel):
                b.setCursor(Qt.CursorShape.PointingHandCursor)
            actions.addWidget(self.btn_one)
            actions.addWidget(self.btn_all)
            actions.addWidget(self.btn_clear)
            actions.addWidget(self.btn_cancel)

            self.show_manual = QCheckBox("显示人工标注")
            self.show_manual.setChecked(True)
            self.show_manual.setStyleSheet("font-size: 12px; color: #475569; padding: 2px;")
            actions.addWidget(self.show_manual)

            self.chk_pre = QCheckBox("使用分支预处理图")
            self.chk_pre.setStyleSheet("font-size: 12px; color: #475569; padding: 2px;")
            self.chk_pre.setToolTip(
                "勾选后按当前分支预处理链生成图片进行推理，并把结果坐标映射回原图坐标系"
            )
            actions.addWidget(self.chk_pre)
            actions.addStretch()
            lay.addLayout(actions)

            status_row = QHBoxLayout()
            status_row.setSpacing(8)
            self.task_status_label = QLabel("就绪（引擎自动：真实优先，缺失回退 Mock）")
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
        finally:
            self._loading_node = False

        # 画布（预览推理结果）
        self.canvas = ImageCanvas()
        self.set_canvas(self.canvas)
        lay.addWidget(self.canvas, 1)

        self.task_combo.currentIndexChanged.connect(self._on_task_changed)
        self.model_combo.currentIndexChanged.connect(self._on_param_changed)
        self.model_combo.editTextChanged.connect(self._on_param_changed)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        self.conf_spin.valueChanged.connect(self._on_param_changed)
        self.iou_spin.valueChanged.connect(self._on_param_changed)
        self.chk_pre.toggled.connect(self._on_param_changed)

        # 接线
        self.btn_one.clicked.connect(self.run_current)
        self.btn_all.clicked.connect(self.run_all)
        self.btn_clear.clicked.connect(self.clear_all)
        self.btn_cancel.clicked.connect(self._cancel_task)
        self.show_manual.toggled.connect(self.refresh)
        self._update_title()

    @staticmethod
    def _field_label(text: str, style: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(style)
        return lbl

    def _populate_tasks(self) -> None:
        self.task_combo.clear()
        for task, spec in self._catalog.items():
            self.task_combo.addItem(str(spec.get("label", task)), task)

    def _populate_models(self, task: str) -> None:
        spec = self._catalog.get(task) or {}
        models = list(spec.get("models") or [])
        self.model_combo.clear()
        for m in models:
            self.model_combo.addItem(str(m), str(m))
        if models:
            self.model_combo.setCurrentIndex(0)

    # ------------------------------------------------------------------ #
    # 右侧参数面板（共享「标签管理」Tab + 本页「说明」Tab）
    # ------------------------------------------------------------------ #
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

        self.detect_note = QLabel(
            "推理结果按本节点 auto 标识（auto:model_infer:<节点>）写入样本，"
            "红色叠加显示，仅供人工参考；人工标注请在「人工标注」节点编辑。"
        )
        self.detect_note.setWordWrap(True)
        self.detect_note.setStyleSheet(
            "font-size: 11px; color: #475569; background: #EFF6FF;"
            " border: 1px solid #BFDBFE; border-radius: 10px; padding: 8px;"
        )
        lay.addWidget(self.detect_note)
        lay.addStretch()

        tabs.addTab(page, "说明")

    # ------------------------------------------------------------------ #
    # 参数
    # ------------------------------------------------------------------ #
    def _task_key(self) -> str:
        data = self.task_combo.currentData()
        return str(data) if data else "detect"

    def _task_label(self) -> str:
        spec = self._catalog.get(self._task_key()) or {}
        return str(spec.get("label", self._task_key()))

    def _model_name(self) -> str:
        data = self.model_combo.currentData()
        if data:
            return str(data)
        return self.model_combo.currentText().strip() or "yolov8n"

    def _engine_key(self) -> str:
        data = self.engine_combo.currentData()
        return str(data) if data else "auto"

    def _engine_label(self, key: str = "") -> str:
        val = key or self._engine_key()
        if val == "mock":
            return "Mock（演示）"
        if val == "yolo":
            return "YOLO"
        if val == "paddleocr":
            return "PaddleOCR"
        return "自动（真实优先）"

    def _on_engine_changed(self, *_args) -> None:
        if self._loading_node:
            return
        self._update_title()
        self._on_param_changed()

    def _conf(self) -> float:
        return float(self.conf_spin.value())

    def _iou(self) -> float:
        return float(self.iou_spin.value())

    def _image_source(self) -> str:
        return "preprocessed" if self.chk_pre.isChecked() else "original"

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

    def _update_title(self) -> None:
        name = self._meta.get("name", "模型推理")
        self.title.setText(
            f"{name} · {self._task_label()} · 引擎：{self._engine_label()}"
        )
        self.title.setToolTip(
            "统一模型推理预标注：自动模式优先真实 YOLO / PaddleOCR，"
            "环境或权重缺失时给出提示并回退 Mock；Mock 模式强制演示输出"
        )

    def _on_task_changed(self, *_args) -> None:
        if self._loading_node:
            return
        self._loading_node = True
        try:
            self._populate_models(self._task_key())
            self._update_title()
        finally:
            self._loading_node = False
        self._on_param_changed()

    def _on_param_changed(self, *_args) -> None:
        if self._loading_node:
            return
        values = {
            "task": self._task_key(),
            "model": self._model_name(),
            "engine": self._engine_key(),
            "conf": self._conf(),
            "iou": self._iou(),
            "image_source": self._image_source(),
        }
        self.ws.update_active_node_params(values)

    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id or "model_infer"
        self._auto_prefix = f"auto:{self._tool_id}:{node_id or 'default'}:"
        self._meta = meta or get_tool(self._tool_id)
        self._catalog = self._meta.get("model_catalog") or inference_catalog()
        self._loading_node = True
        try:
            self._populate_tasks()
            task = str(params.get("task") or "detect")
            idx = self.task_combo.findData(task)
            self.task_combo.setCurrentIndex(idx if idx >= 0 else 0)
            active_task = self._task_key()
            self._populate_models(active_task)
            model = str(params.get("model") or "")
            if model:
                m_idx = self.model_combo.findData(model)
                if m_idx >= 0:
                    self.model_combo.setCurrentIndex(m_idx)
                else:
                    self.model_combo.setCurrentText(model)
            engine = str(params.get("engine") or "auto")
            e_idx = self.engine_combo.findData(engine)
            if e_idx >= 0:
                self.engine_combo.setCurrentIndex(e_idx)
            if "conf" in params:
                self.conf_spin.setValue(float(params.get("conf") or 0.45))
            if "iou" in params:
                self.iou_spin.setValue(float(params.get("iou") or 0.5))
            self.chk_pre.setChecked(
                str(params.get("image_source") or "original") == "preprocessed"
            )
            if self._task_id is None:
                self.task_progress.setVisible(False)
                self._set_status("就绪（引擎自动：真实优先，缺失回退 Mock）")
            self._update_title()
        finally:
            self._loading_node = False
        self.refresh()

    # ------------------------------------------------------------------ #
    # 对外操作：后台推理任务（非阻塞 + 进度 + 取消）
    # ------------------------------------------------------------------ #
    def _set_running(self, running: bool) -> None:
        self.btn_one.setEnabled(not running)
        self.btn_all.setEnabled(not running)
        self.btn_clear.setEnabled(not running)
        self.btn_cancel.setEnabled(running)

    def _set_status(self, text: str, color: str = "#475569", bold: bool = False) -> None:
        weight = "font-weight: 600;" if bold else ""
        self.task_status_label.setStyleSheet(
            f"font-size: 12px; color: {color}; {weight}"
        )
        self.task_status_label.setText(text)

    def _job_summary(self, job: dict) -> dict:
        result = job.get("result") or {}
        try:
            total = int(result.get("total") or len(self._task_sample_ids) or 0)
        except (TypeError, ValueError):
            total = 0
        try:
            processed = int(result.get("processed") or 0)
        except (TypeError, ValueError):
            processed = 0
        try:
            failed = int(result.get("failed") or 0)
        except (TypeError, ValueError):
            failed = 0
        try:
            total_results = int(result.get("total_results") or 0)
        except (TypeError, ValueError):
            total_results = 0
        return {
            "total": total,
            "processed": processed,
            "failed": failed,
            "total_results": total_results,
        }

    def _task_engine_display(self, job: dict) -> tuple:
        res = job.get("result") or {}
        actual = str(res.get("engine") or "")
        requested = str(res.get("requested_engine") or self._engine_key())
        fallback = str(res.get("fallback_reason") or "")
        if actual == "mock":
            label = "Mock"
        elif actual == "yolo":
            label = "YOLO"
        elif actual == "paddleocr":
            label = "PaddleOCR"
        elif requested == "mock":
            label = "Mock"
        else:
            label = "自动"
        note = "Mock 回退" if fallback else label
        return note, fallback

    def _start_task(self, sample_ids: list) -> None:
        if self._task_id is not None:
            self.ws.message("已有推理任务正在运行，请等待完成或先停止", 2500)
            return
        if not sample_ids:
            self.ws.message("没有可推理的样本", 3000)
            return
        project_id = getattr(self.session, "project_id", None)
        if not project_id:
            self.ws.message("未绑定项目，无法创建推理任务", 3000)
            return
        try:
            self.session.flush_pending()
        except Exception:  # noqa: BLE001
            pass
        requested_engine = self._engine_key()
        try:
            job = get_api_client().start_inference_task(
                project_id=int(project_id),
                tool_id=self._tool_id,
                node_id=self._node_id,
                task=self._task_key(),
                model=self._model_name(),
                conf=self._conf(),
                iou=self._iou(),
                sample_ids=list(sample_ids),
                branch_id=self._branch_id(),
                image_source=self._image_source(),
                mock_interval=float(self._mock_interval or 0.0),
                engine=requested_engine,
            )
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"启动推理任务失败：{exc}", 4000)
            return
        self._task_id = int(job.get("id") or 0)
        self._task_sample_ids = list(sample_ids)
        self.task_progress.setValue(0)
        self.task_progress.setVisible(True)
        start_tag = "Mock" if requested_engine == "mock" else "自动"
        self.task_status_label.setToolTip("")
        self._set_status(
            f"已提交推理任务 #{self._task_id}（引擎：{start_tag}）…",
            "#2563EB", bold=True,
        )
        self._set_running(True)
        self._task_timer.start()
        self._poll_task()

    def _poll_task(self) -> None:
        if self._task_id is None:
            self._task_timer.stop()
            return
        try:
            job = get_api_client().get_inference_task(self._task_id)
        except Exception as exc:  # noqa: BLE001
            self._task_timer.stop()
            self._task_id = None
            self._set_running(False)
            self._set_status(f"查询推理任务失败：{exc}", "#DC2626")
            self.ws.message(f"查询推理任务失败：{exc}", 4000)
            return
        status = str(job.get("status", ""))
        summary = self._job_summary(job)
        progress = int(round(float(job.get("progress") or 0.0) * 100))
        self.task_progress.setValue(max(0, min(100, progress)))
        processed = summary["processed"]
        total = summary["total"]
        failed = summary["failed"]
        total_results = summary["total_results"]
        engine_note, fallback_reason = self._task_engine_display(job)
        self.task_status_label.setToolTip(
            f"真实引擎不可用，已回退 Mock：{fallback_reason}"
            if fallback_reason else ""
        )

        if status in ("pending", "running"):
            if job.get("cancel_requested"):
                self._set_status(
                    f"正在取消推理任务 #{self._task_id}…（已处理 {processed}/{total}）",
                    "#B45309", bold=True,
                )
            elif status == "pending":
                self._set_status(
                    f"推理任务 #{self._task_id} 排队中（引擎：{engine_note}）…",
                    "#2563EB", bold=True,
                )
            else:
                self._set_status(
                    f"推理中（{engine_note}）：已处理 {processed}/{total} · "
                    f"结果 {total_results} · 失败 {failed}",
                    "#2563EB", bold=True,
                )
            return

        self._task_timer.stop()
        job_id = self._task_id
        self._task_id = None
        self._set_running(False)
        if status == "success":
            self.task_progress.setValue(100)
            self._set_status(
                f"推理完成（{engine_note}）：已处理 {processed}/{total} · "
                f"结果 {total_results} 条 · 失败 {failed}",
                "#059669", bold=True,
            )
            tail = (
                f"；真实引擎不可用，已回退 Mock：{fallback_reason}"
                if fallback_reason else ""
            )
            self.ws.message(
                f"推理完成（{engine_note}）：已处理 {processed}/{total}，"
                f"结果 {total_results} 条"
                + (f"，失败 {failed}" if failed else "")
                + tail,
                4000,
            )
        elif status == "cancelled":
            self._set_status(
                f"推理已取消（{engine_note}）：已处理 {processed}/{total} · "
                f"结果 {total_results}",
                "#B45309", bold=True,
            )
            self.ws.message(
                f"推理任务 #{job_id} 已取消（已处理 {processed}/{total}）", 3500
            )
        else:
            err = str(job.get("message") or "未知错误")
            self._set_status(f"推理失败：{err}", "#DC2626", bold=True)
            self.ws.message(f"推理任务 #{job_id} 失败：{err}", 4500)
        try:
            self.session.refresh_from_api()
            self.ws.refresh_all()
        except Exception:  # noqa: BLE001
            pass

    def _cancel_task(self) -> None:
        if self._task_id is None:
            return
        job_id = self._task_id
        try:
            job = get_api_client().cancel_inference_task(job_id)
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"取消推理任务失败：{exc}", 3500)
            return
        if str(job.get("status")) == "cancelled":
            self._poll_task()
        else:
            self.btn_cancel.setEnabled(False)
            self._set_status(
                f"正在取消推理任务 #{job_id}…（等待检查点停止）", "#B45309", bold=True
            )
            self._poll_task()

    def run_current(self) -> None:
        sample = self._current()
        if sample is None:
            self.ws.message("请先在底部样本条中点击一张图片", 3000)
            return
        if not sample.db_id:
            self.ws.message("当前样本尚未入库，请重新扫描文件夹", 3000)
            return
        self._start_task([sample.db_id])

    def run_all(self) -> None:
        if not self.session.samples:
            self.ws.message("没有可推理的样本：请先选择图片文件夹", 3000)
            return
        sample_ids = [s.db_id for s in self.session.samples if s.db_id]
        if not sample_ids:
            self.ws.message("没有有效的样本可推理", 3000)
            return
        self._start_task(sample_ids)

    def clear_all(self) -> None:
        cleared = self.session.clear_auto_all(self._auto_prefix)
        self.ws.refresh_all()
        self.ws.message(f"已清除本节点结果：{cleared} 条", 3000)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._task_id is not None and not self._task_timer.isActive():
            self._task_timer.start()
            self._poll_task()

    def hideEvent(self, event) -> None:
        self._task_timer.stop()
        super().hideEvent(event)

    # ------------------------------------------------------------------ #
    def _current(self) -> Optional[Sample]:
        return self.session.current()

    def set_tool_info(self, name: str) -> None:
        self._meta = {**self._meta, "name": name}
        self._update_title()

    def refresh(self) -> None:
        super().refresh()  # 底部样本条
        if hasattr(self, "branch_label"):
            self.branch_label.setText(f"分支：{self._branch_name()}")
        sample = self._current()
        if sample is None:
            self.canvas.set_image_path("")
            self.sample_info.setText("尚无样本\n请先加载图片文件夹并选择一个样本")
            return
        ok = self.canvas.set_image_path(sample.path)
        if not ok:
            self.sample_info.setText(f"无法加载图像：{sample.path}")
            return
        self.canvas.set_overlays(
            build_overlays(sample, show_manual=self.show_manual.isChecked(), show_auto=True)
        )
        self.sample_info.setText(
            f"{sample.name}（{sample.width}×{sample.height}）\n{sample_summary(sample)}"
        )
