"""右侧工作区容器：按节点类型动态加载工具页面，共享同一份项目数据与 Store。"""
from __future__ import annotations

import os
from typing import List, Optional

from PyQt6.QtCore import QEventLoop, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QImageReader
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client
from frontend.core.flow_plan import (
    branch_node_ids,
    downstream_node_ids,
    preprocess_nodes_of_branches,
    select_execution_nodes,
    sort_nodes,
)
from frontend.core.store import Store
from frontend.schema import Sample
from frontend.session import RuntimeSession
from frontend.tools_registry import default_params, get_tool, kind_of
from frontend.ui.common.fa_icons import fa_icon, icon_pixmap
from frontend.ui.common.tool_base_window import ToolBasePanel
from frontend.ui.tools.annotate_page import AnnotatePage
from frontend.ui.tools.detect_page import DetectPage
from frontend.ui.tools.export_page import ExportPage
from frontend.ui.tools.merge_page import MergePage
from frontend.ui.tools.ocr_annotate_page import OcrAnnotatePage
from frontend.ui.tools.preprocess_page import PreprocessPage
from frontend.ui.tools.train_page import TrainPage

_LINK_STYLE = """
QPushButton { background: #2563EB; color: white; border: none; border-radius: 9px;
  padding: 8px 18px; font-size: 13px; font-weight: 600; }
QPushButton:hover { background: #1D4ED8; }
QPushButton:pressed { background: #1E40AF; }
"""


class SourcePage(QWidget):
    """「加载图片」数据源页：选择文件夹并说明共享语义。"""

    def __init__(self, ws) -> None:
        super().__init__()
        self.ws = ws
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(14)

        card = QFrame()
        card.setObjectName("sourceCard")
        card.setStyleSheet(
            "QFrame#sourceCard { background: #FFFFFF; border: 1px solid #E6EAF2;"
            " border-radius: 14px; }"
        )
        body = QVBoxLayout(card)
        body.setContentsMargins(24, 22, 24, 22)
        body.setSpacing(12)

        head = QHBoxLayout()
        head.setSpacing(12)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(icon_pixmap("folder-open", color="#2563EB", size=24))
        icon_lbl.setFixedSize(46, 46)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet(
            "background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 12px;"
        )
        head.addWidget(icon_lbl)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("加载图片 · 数据源")
        title.setStyleSheet("font-size: 18px; font-weight: 700; color: #0F172A;")
        title_box.addWidget(title)
        sub = QLabel("选择一个包含图片的文件夹，扫描出的图片将作为流程的共享样本池")
        sub.setStyleSheet("font-size: 12px; color: #64748B;")
        sub.setWordWrap(True)
        title_box.addWidget(sub)
        head.addLayout(title_box, 1)
        body.addLayout(head)

        tip = QLabel(
            "流程中所有预处理 / 标注 / 推理 / 导出 / 训练节点都消费同一份数据，"
            "各工具只写自己来源的标注，互不覆盖。"
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(
            "font-size: 12px; color: #475569; background: #EFF6FF;"
            " border: 1px solid #BFDBFE; border-radius: 10px; padding: 12px;"
        )
        body.addWidget(tip)

        self.btn_choose = QPushButton("选择图片文件夹")
        self.btn_choose.setIcon(
            fa_icon("folder-open", normal="#FFFFFF", active="#FFFFFF", on="#FFFFFF", size=16)
        )
        self.btn_choose.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_choose.setStyleSheet(_LINK_STYLE)
        self.btn_choose.clicked.connect(self.ws.open_folder_dialog)
        body.addWidget(self.btn_choose, 0, Qt.AlignmentFlag.AlignLeft)

        self.folder_label = QLabel("尚未选择文件夹")
        self.folder_label.setWordWrap(True)
        self.folder_label.setStyleSheet(
            "font-size: 12px; color: #64748B; padding: 2px;"
        )
        body.addWidget(self.folder_label)

        self.stat_label = QLabel("")
        self.stat_label.setStyleSheet(
            "font-size: 13px; font-weight: 600; color: #047857; background: #ECFDF5;"
            " border: 1px solid #A7F3D0; border-radius: 8px; padding: 8px 12px;"
        )
        self.stat_label.setVisible(False)
        body.addWidget(self.stat_label)

        hint = QLabel("之后：点击左侧流程节点进入对应工作区；点击底部缩略图即可标注 / 查看。")
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 12px; color: #94A3B8; padding-top: 4px;")
        body.addWidget(hint)

        root.addWidget(card, 0, Qt.AlignmentFlag.AlignTop)
        root.addStretch()

    def refresh(self) -> None:
        s = self.ws.session
        if not s.folder:
            self.folder_label.setText("尚未选择文件夹")
            self.stat_label.setText("")
            self.stat_label.setVisible(False)
        else:
            self.folder_label.setText(f"当前文件夹：{s.folder}")
            labeled = sum(1 for sm in s.samples if s.has_manual(sm))
            self.stat_label.setText(
                f"共 {len(s.samples)} 张图片 · {labeled} 张已有人工标注"
            )
            self.stat_label.setVisible(True)


class FlowWorkspace(QWidget):
    """右侧工作区主容器（页面注册表 + 节点参数绑定）。"""

    sig_message = pyqtSignal(str, int)
    sig_source_changed = pyqtSignal(str)
    sig_save_status = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.session = RuntimeSession()
        self.session.sig_save_status.connect(self.sig_save_status)
        self.session.sig_sync_error.connect(lambda msg: self.message(msg, 5000))
        self.session.sig_reloaded.connect(self._on_session_reloaded)
        self.store = Store(self)
        self._pipeline_ctrl = None
        self._active_node_id: str = ""
        self._active_tool_id: str = ""
        self._active_kind: str = ""
        self._build_ui()

    def flush_pending(self) -> None:
        self.session.flush_pending()

    def _on_session_reloaded(self) -> None:
        self.refresh_all()

    # ------------------------------------------------------------------ #
    # 项目与流程绑定
    # ------------------------------------------------------------------ #
    def attach_pipeline(self, controller) -> None:
        self._pipeline_ctrl = controller
        if hasattr(controller, "node_removed"):
            controller.node_removed.connect(self.on_node_removed)
        if hasattr(controller, "node_params_changed"):
            controller.node_params_changed.connect(self.mark_nodes_stale)
        if hasattr(controller, "structure_changed"):
            controller.structure_changed.connect(self.mark_branch_stale)
        if hasattr(controller, "execute_requested"):
            controller.execute_requested.connect(self._on_execute_requested)

    def bind_project(
        self,
        project_id: int,
        source_folder: str = "",
        root_dir: str = "",
        branches=None,
        active_branch: str = "default",
    ) -> None:
        self.session.bind_project(
            project_id,
            source_folder=source_folder,
            root_dir=root_dir,
            branches=branches,
            active_branch=active_branch,
        )
        self.store.set("project.id", project_id)
        self.store.set("project.root_dir", root_dir or "")
        self.store.set("project.branch", self.session.active_branch)
        self._active_node_id = ""
        self._active_tool_id = ""
        self._active_kind = ""
        self.pages.setCurrentWidget(self.source_page)
        self.refresh_all()

    def set_branches(self, branches) -> None:
        self.session.set_branches(branches, reload_on_change=True)

    def set_active_branch(self, branch_id: str) -> bool:
        changed = self.session.switch_branch(branch_id)
        self.store.set("project.branch", self.session.active_branch)
        if changed:
            self.message(
                f"已切换到分支「{self.session.branch_name()}」（仅显示该分支标注）", 3000
            )
        self.refresh_all()
        return changed

    def reset(self) -> None:
        self.session.reset()
        self._active_node_id = ""
        self._active_tool_id = ""
        self._active_kind = ""
        self.pages.setCurrentWidget(self.source_page)
        self.refresh_all()

    def on_node_removed(self, instance_id: str) -> None:
        if instance_id and instance_id == self._active_node_id:
            self._active_node_id = ""
            self._active_tool_id = ""
            self._active_kind = ""
            self.pages.setCurrentWidget(self.source_page)
            self.refresh_all()

    # ------------------------------------------------------------------ #
    # 节点状态 / 过期提示（串行执行语义）
    # ------------------------------------------------------------------ #
    def _set_node_status(self, node_id: str, status: str, detail: str = "") -> None:
        ctrl = self._pipeline_ctrl
        if ctrl is not None and hasattr(ctrl, "set_node_status"):
            ctrl.set_node_status(str(node_id or ""), status, detail)

    def _get_node_status(self, node_id: str) -> str:
        ctrl = self._pipeline_ctrl
        if ctrl is not None and hasattr(ctrl, "get_node_status"):
            return str(ctrl.get_node_status(str(node_id or "")) or "")
        return ""

    def _mark_stale(self, node_ids, detail: str) -> None:
        ctrl = self._pipeline_ctrl
        if ctrl is None or not hasattr(ctrl, "set_node_status"):
            return
        for nid in node_ids or []:
            nid = str(nid or "")
            if not nid:
                continue
            current = self._get_node_status(nid)
            if current in ("success", "failed"):
                ctrl.set_node_status(nid, "stale", detail)

    def _all_nodes(self) -> list:
        ctrl = self._pipeline_ctrl
        if ctrl is not None and hasattr(ctrl, "pipeline_nodes"):
            return list(ctrl.pipeline_nodes() or [])
        return []

    def mark_nodes_stale(self, changed_node_id: str = "") -> None:
        """节点参数变更：该节点及其同分支下游节点标记为过期。"""
        nodes = self._all_nodes()
        changed = str(changed_node_id or "")
        if not changed:
            return
        ids = [changed] + downstream_node_ids(nodes, changed)
        self._mark_stale(ids, "节点参数已变更，需重新执行")

    def mark_branch_stale(self, branch_id: str = "") -> None:
        """分支内新增/移除节点：该分支已执行节点标记为过期。"""
        if not branch_id:
            return
        nodes = self._all_nodes()
        self._mark_stale(
            branch_node_ids(nodes, branch_id), "流程节点已变更，需重新执行"
        )

    def _mark_downstream_stale(
        self, node_id: str, selected_ids: set, all_nodes: list
    ) -> None:
        """单节点/执行到当前后，未包含在本次执行内的下游节点标记过期。"""
        for did in downstream_node_ids(all_nodes, node_id):
            if did in selected_ids:
                continue
            self._mark_stale([did], "上游节点已重新执行，需重新运行")

    def _on_execute_requested(self, mode: str, node_id: str) -> None:
        nodes = self._all_nodes()
        if not nodes:
            self.message("请先向流程中添加工具", 3000)
            return
        self.run_flow(nodes, mode=mode, target_node_id=node_id)

    # ------------------------------------------------------------------ #
    # UI
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        self.pages = QStackedWidget()
        self.source_page = SourcePage(self)
        self.annotate_page = AnnotatePage(self)
        self.ocr_page = OcrAnnotatePage(self)
        self.preprocess_page = PreprocessPage(self)
        self.detect_page = DetectPage(self)
        self.export_page = ExportPage(self)
        self.merge_page = MergePage(self)
        self.train_page = TrainPage(self)
        self.info_page = ToolBasePanel()
        info_host = QWidget()
        lay = QVBoxLayout(info_host)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.info_page)
        self._info_host = info_host

        for w in (
            self.source_page, self.annotate_page, self.ocr_page,
            self.preprocess_page, self.detect_page, self.export_page,
            self.merge_page, self.train_page, info_host,
        ):
            self.pages.addWidget(w)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.pages)
        self.setLayout(root)

        self.pages.setCurrentWidget(self.source_page)
        self.source_page.refresh()

    def message(self, text: str, timeout: int = 3000) -> None:
        self.sig_message.emit(text, timeout)

    # ------------------------------------------------------------------ #
    # 当前节点参数绑定
    # ------------------------------------------------------------------ #
    def active_node_params(self) -> dict:
        if self._pipeline_ctrl is not None and self._active_node_id:
            return self._pipeline_ctrl.node_params(self._active_node_id)
        return dict(self.store.get("active.params", {}) or {})

    def update_active_node_params(self, values: dict) -> None:
        if not values:
            return
        merged = self.active_node_params()
        merged.update(values)
        self.store.set("active.params", merged)
        if self._pipeline_ctrl is not None and self._active_node_id:
            self._pipeline_ctrl.update_node_params(self._active_node_id, values)

    # ------------------------------------------------------------------ #
    # 数据源（加载图片）
    # ------------------------------------------------------------------ #
    def open_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "选择图片文件夹", os.path.expanduser("~")
        )
        if folder:
            self.load_folder(folder)

    def load_folder(self, folder: str) -> None:
        if self.session.project_id is None:
            self.message("请先选择或创建项目", 3000)
            return
        samples = self.session.load_folder(folder, recursive=True)
        self._ensure_sample_size(self.session.current())
        if self._active_tool_id == "image_loader":
            self.update_active_node_params({"folder": folder, "recursive": True})
        self.sig_source_changed.emit(folder)
        self.refresh_all()
        self.message(f"数据源已就绪：共 {len(samples)} 张图片（按页按需加载）", 3000)
        if samples and not self._active_node_id:
            self.activate_tool("manual_label", "人工标注")

    def add_samples_dialog(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "添加样本图片",
            os.path.expanduser("~"),
            "Images (*.png *.jpg *.jpeg *.bmp *.webp *.gif)",
        )
        if files:
            self.add_samples(files)

    def add_samples(self, paths: List[str]) -> None:
        added = self.session.add_files(paths)
        self._ensure_sample_size(self.session.current())
        self.refresh_all()
        self.message(f"已添加 {len(added)} 张样本", 3000)

    def _ensure_sample_size(self, sample: Optional[Sample]) -> None:
        """只对当前显示的样本读取尺寸（不批量加载，也不阻塞写库）。"""
        if sample is None or (sample.width and sample.height):
            return
        try:
            size = QImageReader(sample.path).size()
            if size.isValid():
                sample.width, sample.height = size.width(), size.height()
            else:
                sample.width = sample.height = 0
        except Exception:  # noqa: BLE001 - 个别损坏文件不影响整体
            sample.width = sample.height = 0

    def set_current_sample_index(self, index: int) -> None:
        if not self.session.set_current_by_index(index):
            return
        self._ensure_sample_size(self.session.current())
        if self._active_kind in ("", "source"):
            self.pages.setCurrentWidget(self.annotate_page)
        self._refresh_active_page()

    def _refresh_active_page(self) -> None:
        page = self.pages.currentWidget()
        if page is self._info_host:
            return
        if hasattr(page, "refresh"):
            page.refresh()

    def refresh_all(self) -> None:
        """只刷新当前可见页面；隐藏页面在切换进入时再刷新。"""
        self._refresh_active_page()

    # ------------------------------------------------------------------ #
    # 节点 → 页面路由（页面注册表，避免 if tool_id 硬编码）
    # ------------------------------------------------------------------ #
    def _node_params(self, instance_id: str, tool_id: str) -> dict:
        params = default_params(tool_id)
        if self._pipeline_ctrl is not None and instance_id:
            params.update(self._pipeline_ctrl.node_params(instance_id))
        if tool_id == "image_loader" and not params.get("folder") and self.session.folder:
            params["folder"] = self.session.folder
        return params

    def activate_node(self, instance_id: str, tool_id: str, name: str = "") -> None:
        """点击左侧流程节点：按节点类型加载右侧工具工作区。"""
        try:
            meta = get_tool(tool_id)
        except KeyError:
            self.message(f"未知工具：{tool_id}", 3000)
            return
        self._active_node_id = instance_id or ""
        self._active_tool_id = tool_id
        kind = kind_of(meta)
        self._active_kind = kind
        params = self._node_params(instance_id, tool_id)
        self.store.set("active.node_id", self._active_node_id)
        self.store.set("active.tool_id", tool_id)
        self.store.set("active.params", params)

        page_id = meta.get("page", "")
        if kind == "source" or page_id == "source":
            self.source_page.refresh()
            self.pages.setCurrentWidget(self.source_page)
            self.message("已打开数据源：加载图片节点", 2000)
            return
        if page_id == "ocr_label":
            self.ocr_page.set_node(self._active_node_id, tool_id, meta, params)
            self.ocr_page.refresh()
            self.pages.setCurrentWidget(self.ocr_page)
            self.message(f"已打开「{meta['name']}」", 2000)
            return
        if kind == "annotate" or page_id == "annotate_rect":
            self.annotate_page.set_node(self._active_node_id, tool_id, meta, params)
            self.annotate_page.refresh()
            self.pages.setCurrentWidget(self.annotate_page)
            self.message(f"已打开「{meta['name']}」", 2000)
            return
        if kind == "preprocess" or page_id == "preprocess":
            self.preprocess_page.set_node(self._active_node_id, tool_id, meta, params)
            self.preprocess_page.refresh()
            self.pages.setCurrentWidget(self.preprocess_page)
            self.message(f"已打开「{meta['name']}」", 2000)
            return
        if kind == "export" or page_id == "export":
            self.export_page.set_node(self._active_node_id, tool_id, meta, params)
            self.export_page.refresh()
            self.pages.setCurrentWidget(self.export_page)
            self.message(f"已打开「{meta['name']}」", 2000)
            return
        if kind == "merge" or page_id == "merge":
            self.merge_page.set_node(self._active_node_id, tool_id, meta, params)
            self.merge_page.refresh()
            self.pages.setCurrentWidget(self.merge_page)
            self.message(f"已打开「{meta['name']}」", 2000)
            return
        if kind == "train" or page_id == "train":
            self.train_page.set_node(self._active_node_id, tool_id, meta, params)
            self.train_page.refresh()
            self.pages.setCurrentWidget(self.train_page)
            self.message(f"已打开「{meta['name']}」", 2000)
            return
        if kind == "infer" or page_id == "detect":
            if hasattr(self.detect_page, "set_node"):
                self.detect_page.set_node(self._active_node_id, tool_id, meta, params)
            else:
                self.detect_page.set_tool_info(meta.get("name", tool_id))
            self.detect_page.refresh()
            self.pages.setCurrentWidget(self.detect_page)
            self.message(f"已打开「{meta['name']}」", 2000)
            return
        try:
            self.info_page.show_dependency(tool_id)
        except KeyError:
            self.message(f"未知工具：{tool_id}", 3000)
            return
        self.pages.setCurrentWidget(self._info_host)
        self.message(f"已显示「{meta['name']}」信息", 2000)

    def activate_tool(self, tool_id: str, _name: str = "") -> None:
        """兼容旧调用：按工具 id 查找流程节点并激活。"""
        instance_id = ""
        if self._pipeline_ctrl is not None:
            nodes = getattr(self._pipeline_ctrl, "pipeline_nodes", lambda: [])()
            for node in nodes:
                if node.get("tool_id") == tool_id:
                    instance_id = node.get("id", "")
                    break
        self.activate_node(instance_id, tool_id, _name)

    # ------------------------------------------------------------------ #
    # 「▶ 执行」：串行执行流程节点（同层从左到右），带节点状态/单节点/执行到当前
    # ------------------------------------------------------------------ #
    def _wait_task_job(self, getter, job_id: int, node_ids, name: str) -> dict:
        """等待后台任务结束（不阻塞 Qt 事件循环，节点状态实时更新）。"""
        if isinstance(node_ids, str):
            node_ids = [node_ids]
        node_ids = [str(n or "") for n in (node_ids or []) if n]
        while True:
            if not job_id:
                raise RuntimeError(f"未获取到「{name}」后台任务 ID")
            job = getter(int(job_id))
            status = str(job.get("status") or "")
            if status in ("pending", "running"):
                detail = str(job.get("message") or f"{name} 执行中")
                if job.get("cancel_requested"):
                    detail = "正在取消…"
                for nid in node_ids:
                    self._set_node_status(nid, "running", detail)
                loop = QEventLoop()
                QTimer.singleShot(150, loop.quit)
                loop.exec()
                continue
            return job

    def run_flow(
        self, nodes=None, mode: str = "all", target_node_id: str = ""
    ) -> bool:
        if nodes is None:
            nodes = self._all_nodes()
        if not nodes:
            self.message("请先向流程中添加工具", 3000)
            return False
        if isinstance(nodes[0], str):
            # 兼容旧版传入 tool_ids
            nodes = [
                {
                    "id": f"n{i + 1}",
                    "tool_id": tid,
                    "params": default_params(tid),
                    "level": i,
                    "order": 0,
                    "branch_id": self.session.active_branch or "default",
                }
                for i, tid in enumerate(nodes)
            ]
        if not self.session.folder or not self.session.samples:
            self.message("请先在「加载图片」中选择图片文件夹", 3000)
            self.activate_tool("image_loader", "加载图片")
            return False
        if not self.session.project_id:
            self.message("未绑定项目", 3000)
            return False

        # 执行前先同步未落库的人工标注编辑，保证推理/导出读取到最新标注
        self.session.flush_pending()

        ordered = sort_nodes(nodes)
        selected = select_execution_nodes(ordered, mode, target_node_id)
        if not selected:
            if mode in ("single", "to_node"):
                self.message("未找到要执行的流程节点", 3000)
            else:
                self.message("流程中没有可自动执行的节点", 3000)
            return False
        selected_ids = {str(n.get("id") or "") for n in selected}
        for node in selected:
            nid = str(node.get("id") or "")
            if nid:
                self._set_node_status(nid, "pending", "等待串行执行")
        if mode == "single":
            target = selected[0]
            try:
                tname = get_tool(str(target.get("tool_id") or "")).get("name", target.get("tool_id"))
            except KeyError:
                tname = str(target.get("tool_id") or "")
            self.message(f"执行节点：{tname}（串行语义）", 2500)
        elif mode == "to_node":
            self.message(
                f"串行执行到节点 #{target_node_id}（按层级从上到下、同层从左到右）",
                3000,
            )

        api = get_api_client()
        sample_ids = [s.db_id for s in self.session.samples if s.db_id]
        parts: List[str] = []
        executed_ids: set = set()
        failed = False
        branch_pre = preprocess_nodes_of_branches(ordered)
        try:
            for node in selected:
                node_id = str(node.get("id") or "")
                if not node_id or node_id in executed_ids:
                    continue
                tool_id = str(node.get("tool_id") or "")
                params = node.get("params") or {}
                node_branch = str(
                    node.get("branch_id") or self.session.active_branch or "default"
                )
                try:
                    meta = get_tool(tool_id)
                except KeyError:
                    err = f"未知工具：{tool_id}"
                    self._set_node_status(node_id, "failed", err)
                    self.message(f"流程执行失败于节点 #{node_id}：{err}", 6000)
                    failed = True
                    break
                kind = kind_of(meta)
                name = meta.get("name", tool_id)
                self._set_node_status(node_id, "running", f"正在执行：{name}（串行）")

                try:
                    if kind == "preprocess":
                        all_branch_pp = branch_pre.get(node_branch, [])
                        all_pp_ids = [str(n.get("id") or "") for n in all_branch_pp]
                        group_nodes = [
                            n for n in all_branch_pp
                            if str(n.get("id") or "") in selected_ids
                        ]
                        can_chain = (
                            bool(group_nodes)
                            and len(group_nodes) == len(all_branch_pp)
                            and {str(n.get("id") or "") for n in group_nodes}
                            == set(all_pp_ids)
                        )
                        if can_chain:
                            group_ids = [str(gn.get("id") or "") for gn in group_nodes]
                            for gn in group_nodes:
                                gid = str(gn.get("id") or "")
                                self._set_node_status(
                                    gid, "running",
                                    f"按分支预处理链执行（分支 {node_branch}）",
                                )
                            pre_job = api.start_preprocess_task(
                                self.session.project_id,
                                branch_id=node_branch,
                                sample_ids=sample_ids,
                                use_cache=True,
                            )
                            final_pre = self._wait_task_job(
                                api.get_preprocess_task,
                                int((pre_job or {}).get("id") or 0),
                                group_ids,
                                name,
                            )
                            pre_status = str(final_pre.get("status") or "")
                            if pre_status == "cancelled":
                                raise RuntimeError("预处理任务已取消")
                            if pre_status != "success":
                                raise RuntimeError(
                                    str(final_pre.get("message") or "预处理任务失败")
                                )
                            pre_res = final_pre.get("result") or {}
                            pre_detail = (
                                f"分支预处理链完成（分支 {node_branch} · "
                                f"已处理 {pre_res.get('processed', 0)}/"
                                f"{pre_res.get('total', 0)}）"
                            )
                            for gn in group_nodes:
                                gid = str(gn.get("id") or "")
                                try:
                                    gn_name = get_tool(
                                        str(gn.get("tool_id") or "")
                                    ).get("name", gn.get("tool_id"))
                                except KeyError:
                                    gn_name = str(gn.get("tool_id") or "")
                                executed_ids.add(gid)
                                self._set_node_status(gid, "success", pre_detail)
                                self._mark_downstream_stale(
                                    gid, selected_ids, ordered
                                )
                                parts.append(f"{gn_name}（分支 {node_branch}）")
                        else:
                            api.preprocess_run(
                                self.session.project_id,
                                tool_id,
                                params,
                                sample_ids,
                                branch_id=node_branch,
                            )
                            executed_ids.add(node_id)
                            self._set_node_status(
                                node_id, "success",
                                f"单节点预处理完成（分支 {node_branch}）",
                            )
                            self._mark_downstream_stale(
                                node_id, selected_ids, ordered
                            )
                            parts.append(f"{name}（分支 {node_branch}）")
                    elif kind == "infer":
                        job = api.start_inference_task(
                            project_id=self.session.project_id,
                            tool_id=tool_id,
                            node_id=node_id,
                            task=str(params.get("task") or "detect"),
                            model=str(params.get("model") or ""),
                            conf=float(params.get("conf") or 0.45),
                            iou=float(params.get("iou") or 0.5),
                            sample_ids=sample_ids,
                            branch_id=node_branch,
                            image_source=str(
                                params.get("image_source") or "original"
                            ),
                            engine=str(params.get("engine") or "auto"),
                        )
                        job_id = int((job or {}).get("id") or 0)
                        final_job = self._wait_task_job(
                            api.get_inference_task, job_id, node_id, name
                        )
                        status = str(final_job.get("status") or "")
                        if status == "success":
                            res = final_job.get("result") or {}
                            detail = (
                                f"已处理 {res.get('processed', 0)}/"
                                f"{res.get('total', 0)} · "
                                f"结果 {res.get('total_results', 0)} 条"
                            )
                            if res.get("failed"):
                                detail += f" · 失败 {res['failed']}"
                            executed_ids.add(node_id)
                            self._set_node_status(node_id, "success", detail)
                            self._mark_downstream_stale(
                                node_id, selected_ids, ordered
                            )
                            parts.append(f"{name}（分支 {node_branch}，{detail}）")
                        elif status == "cancelled":
                            raise RuntimeError("推理任务已取消")
                        else:
                            raise RuntimeError(
                                str(final_job.get("message") or "推理任务失败")
                            )
                    elif kind == "export":
                        fmt = str(params.get("format") or "yolo_det").strip() or "yolo_det"
                        merge_branches = bool(params.get("merge_branches", False))
                        if fmt.startswith("paddleocr"):
                            mode = "rec" if fmt.endswith("_rec") else "det"
                            exp_job = api.start_export_paddleocr_task(
                                project_id=self.session.project_id,
                                output_dir=str(params.get("output_dir") or ""),
                                mode=mode,
                                include_auto=bool(params.get("include_auto", False)),
                                copy_images=bool(params.get("copy_images", True)),
                                branch_id=node_branch,
                                image_source=str(
                                    params.get("image_source") or "original"
                                ),
                                merge_branches=merge_branches,
                            )
                        else:
                            exp_job = api.start_export_dataset_task(
                                project_id=self.session.project_id,
                                output_dir=str(params.get("output_dir") or ""),
                                include_auto=bool(params.get("include_auto", False)),
                                copy_images=bool(params.get("copy_images", True)),
                                format=fmt,
                                image_source=str(
                                    params.get("image_source") or "original"
                                ),
                                val_ratio=float(params.get("val_ratio", 0.2) or 0.0),
                                test_ratio=float(params.get("test_ratio", 0.0) or 0.0),
                                seed=int(params.get("seed", 42) or 0),
                                generate_configs=bool(
                                    params.get("generate_configs", False)
                                ),
                                branch_id=node_branch,
                                merge_branches=merge_branches,
                            )
                        exp_job_id = int((exp_job or {}).get("id") or 0)
                        final_exp = self._wait_task_job(
                            api.get_export_task, exp_job_id, node_id, name
                        )
                        exp_status = str(final_exp.get("status") or "")
                        if exp_status == "cancelled":
                            raise RuntimeError("导出任务已取消")
                        if exp_status != "success":
                            raise RuntimeError(
                                str(final_exp.get("message") or "导出任务失败")
                            )
                        exp_res = final_exp.get("result") or {}
                        exp_detail = (
                            f"导出完成（分支 {node_branch} · "
                            f"{exp_res.get('exported_images', 0)} 张图 · "
                            f"{exp_res.get('total_boxes', 0)} 标注）"
                        )
                        executed_ids.add(node_id)
                        self._set_node_status(node_id, "success", exp_detail)
                        self._mark_downstream_stale(node_id, selected_ids, ordered)
                        parts.append(f"{name}（分支 {node_branch}）")
                    elif kind == "merge":
                        merge_paths = [
                            str(p).strip()
                            for p in (params.get("dataset_paths") or [])
                            if str(p).strip()
                        ]
                        if not merge_paths:
                            raise RuntimeError(
                                "未配置输入数据集：请打开数据集合并节点添加目录"
                            )
                        merge_job = api.start_merge_task(
                            self.session.project_id,
                            dataset_paths=merge_paths,
                            output_dir=str(params.get("output_dir") or ""),
                            copy_images=bool(params.get("copy_images", True)),
                            class_strategy=str(
                                params.get("class_strategy") or "union"
                            ),
                            conflict_policy=str(
                                params.get("conflict_policy") or "rename"
                            ),
                            split_policy=str(params.get("split_policy") or "keep"),
                            val_ratio=float(params.get("val_ratio", 0.2) or 0.0),
                            test_ratio=float(params.get("test_ratio", 0.0) or 0.0),
                            seed=int(params.get("seed", 42) or 0),
                        )
                        merge_job_id = int((merge_job or {}).get("id") or 0)
                        final_merge = self._wait_task_job(
                            api.get_merge_task, merge_job_id, node_id, name
                        )
                        merge_status = str(final_merge.get("status") or "")
                        if merge_status == "cancelled":
                            raise RuntimeError("数据集合并任务已取消")
                        if merge_status != "success":
                            raise RuntimeError(
                                str(final_merge.get("message") or "数据集合并任务失败")
                            )
                        merge_res = final_merge.get("result") or {}
                        merged_dir = str(merge_res.get("output_dir") or "")
                        merge_detail = (
                            f"合并完成（{merge_res.get('exported_images', 0)} 张图 · "
                            f"{merge_res.get('total_boxes', 0)} 标注 → {merged_dir}）"
                        )
                        executed_ids.add(node_id)
                        self._set_node_status(node_id, "success", merge_detail)
                        # 自动把合并结果目录绑定到后继训练节点
                        succ_ids: List[str] = []
                        if self._pipeline_ctrl is not None and hasattr(
                            self._pipeline_ctrl, "successors_of"
                        ):
                            try:
                                succ_ids = [
                                    str(x)
                                    for x in (self._pipeline_ctrl.successors_of(node_id) or [])
                                ]
                            except Exception:  # noqa: BLE001
                                succ_ids = []
                        for next_id in succ_ids:
                            next_node = next(
                                (
                                    n for n in ordered
                                    if str(n.get("id") or "") == next_id
                                ),
                                None,
                            )
                            if next_node is None:
                                continue
                            try:
                                next_kind = kind_of(
                                    get_tool(str(next_node.get("tool_id") or ""))
                                )
                            except KeyError:
                                continue
                            if next_kind != "train":
                                continue
                            if not isinstance(next_node.get("params"), dict):
                                next_node["params"] = {}
                            next_node["params"]["dataset_path"] = merged_dir
                            if hasattr(self._pipeline_ctrl, "update_node_params"):
                                try:
                                    self._pipeline_ctrl.update_node_params(
                                        next_id, {"dataset_path": merged_dir}
                                    )
                                except Exception:  # noqa: BLE001
                                    pass
                        self._mark_downstream_stale(node_id, selected_ids, ordered)
                        parts.append(f"{name}（{merge_detail}）")
                    elif kind == "train":
                        framework = str(
                            params.get("framework") or "yolo"
                        ).strip().lower()
                        job_type = str(params.get("job_type") or "").strip()
                        if job_type not in ("train_yolo", "train_paddleocr"):
                            job_type = (
                                "train_paddleocr"
                                if framework == "paddleocr"
                                else "train_yolo"
                            )
                        dataset_path = str(params.get("dataset_path") or "").strip()
                        if not dataset_path:
                            raise RuntimeError(
                                "未配置训练数据集：请先打开训练节点选择数据集，"
                                "再执行或直接加入训练池"
                            )
                        job_params = dict(params)
                        job_params.pop("dataset_path", None)
                        job_params.pop("job_type", None)
                        job = api.create_job(
                            self.session.project_id,
                            job_type,
                            dataset_path,
                            params=job_params,
                            name="",
                        )
                        job_id = int((job or {}).get("id") or 0)
                        job_name = str(
                            (job or {}).get("name") or f"{job_type}#{job_id}"
                        )
                        detail = f"已加入训练池：{job_name} (#{job_id})"
                        executed_ids.add(node_id)
                        self._set_node_status(node_id, "success", detail)
                        self._mark_downstream_stale(node_id, selected_ids, ordered)
                        parts.append(f"{name}（{detail}）")
                    elif kind == "annotate":
                        executed_ids.add(node_id)
                        self._set_node_status(
                            node_id, "success", "人工在画布完成"
                        )
                        self._mark_downstream_stale(node_id, selected_ids, ordered)
                        parts.append(f"{name}（人工在画布完成）")
                    elif kind == "source":
                        executed_ids.add(node_id)
                        self._set_node_status(
                            node_id, "success",
                            f"数据源就绪：{len(self.session.samples)} 张",
                        )
                        self._mark_downstream_stale(node_id, selected_ids, ordered)
                        parts.append(f"{name}（数据源就绪）")
                    else:
                        executed_ids.add(node_id)
                        self._set_node_status(node_id, "success", "无需自动执行")
                        self._mark_downstream_stale(node_id, selected_ids, ordered)
                        parts.append(f"{name}（无需自动执行）")
                except Exception as exc:  # noqa: BLE001
                    err = str(exc) or exc.__class__.__name__
                    self._set_node_status(node_id, "failed", err)
                    for rem in selected:
                        rid = str(rem.get("id") or "")
                        if (
                            rid
                            and rid not in executed_ids
                            and rid != node_id
                            and self._get_node_status(rid) in ("pending", "running")
                        ):
                            self._set_node_status(
                                rid, "stale", f"上游节点「{name}」失败，未执行"
                            )
                    self.message(
                        f"流程执行失败于节点「{name}」（#{node_id}）：{err}", 6000
                    )
                    failed = True
                    break
        finally:
            try:
                self.session.refresh_from_api()
            except Exception:  # noqa: BLE001
                pass
            self.refresh_all()
        if failed:
            return False
        if parts:
            self.message("执行完成（串行）：" + "；".join(parts), 5000)
        else:
            self.message("流程中没有可自动执行的节点", 3000)
        return True
