"""右侧工作区容器：按节点类型动态加载工具页面，共享同一份项目数据与 Store。"""
from __future__ import annotations

import os
from typing import List, Optional

from PyQt6.QtCore import Qt, pyqtSignal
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
from frontend.core.store import Store
from frontend.schema import Sample
from frontend.session import RuntimeSession
from frontend.tools_registry import default_params, get_tool, kind_of
from frontend.ui.common.fa_icons import fa_icon, icon_pixmap
from frontend.ui.common.tool_base_window import ToolBasePanel
from frontend.ui.tools.annotate_page import AnnotatePage
from frontend.ui.tools.detect_page import DetectPage
from frontend.ui.tools.export_page import ExportPage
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
            self.train_page, info_host,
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
    # 「▶ 执行」：按流程节点顺序执行预处理 / 推理 / 导出
    # ------------------------------------------------------------------ #
    def run_flow(self, nodes=None) -> None:
        if nodes is None:
            nodes = self._pipeline_ctrl.pipeline_nodes() if self._pipeline_ctrl else []
        if not nodes:
            self.message("请先向流程中添加工具", 3000)
            return
        if isinstance(nodes[0], str):
            # 兼容旧版传入 tool_ids
            nodes = [{"tool_id": tid, "params": default_params(tid)} for tid in nodes]
        if not self.session.folder or not self.session.samples:
            self.message("请先在「加载图片」中选择图片文件夹", 3000)
            self.activate_tool("image_loader", "加载图片")
            return
        if not self.session.project_id:
            self.message("未绑定项目", 3000)
            return

        # 执行前先同步未落库的人工标注编辑，保证推理/导出读取到最新标注
        self.session.flush_pending()

        ordered = sorted(
            [n for n in nodes if isinstance(n, dict)],
            key=lambda n: (int(n.get("level", 0) or 0), int(n.get("order", 0) or 0)),
        )
        api = get_api_client()
        sample_ids = [s.db_id for s in self.session.samples if s.db_id]
        parts: List[str] = []
        preprocessed_branches: set = set()
        try:
            for node in ordered:
                tool_id = node.get("tool_id", "")
                params = node.get("params") or {}
                node_branch = str(
                    node.get("branch_id") or self.session.active_branch or "default"
                )
                try:
                    meta = get_tool(tool_id)
                except KeyError:
                    continue
                kind = kind_of(meta)
                name = meta.get("name", tool_id)
                if kind == "preprocess":
                    if node_branch not in preprocessed_branches:
                        # 同一分支的预处理节点合并为完整分支链执行（按链哈希缓存派生图）
                        api.preprocess_branch(
                            self.session.project_id,
                            branch_id=node_branch,
                            sample_ids=sample_ids,
                            use_cache=True,
                        )
                        preprocessed_branches.add(node_branch)
                    parts.append(f"{name}（分支 {node_branch}）")
                elif kind == "infer":
                    api.run_detection(
                        tool_id=tool_id,
                        node_id=str(node.get("id") or ""),
                        task=str(params.get("task") or "detect"),
                        model=str(params.get("model") or ""),
                        conf=float(params.get("conf") or 0.45),
                        iou=float(params.get("iou") or 0.5),
                        sample_ids=sample_ids,
                        branch_id=node_branch,
                        image_source=str(params.get("image_source") or "original"),
                    )
                    parts.append(f"{name}（分支 {node_branch}）")
                elif kind == "export":
                    if tool_id == "export_paddleocr":
                        api.export_paddleocr(
                            project_id=self.session.project_id,
                            output_dir=str(params.get("output_dir") or ""),
                            mode=str(params.get("mode") or "det"),
                            include_auto=bool(params.get("include_auto", False)),
                            copy_images=bool(params.get("copy_images", True)),
                            branch_id=node_branch,
                            image_source=str(params.get("image_source") or "original"),
                        )
                    else:
                        api.export_dataset(
                            project_id=self.session.project_id,
                            output_dir=str(params.get("output_dir") or ""),
                            include_auto=bool(params.get("include_auto", False)),
                            copy_images=bool(params.get("copy_images", True)),
                            format=str(params.get("format") or "yolo_det"),
                            image_source=str(params.get("image_source") or "original"),
                            val_ratio=float(params.get("val_ratio", 0.2) or 0.0),
                            test_ratio=float(params.get("test_ratio", 0.0) or 0.0),
                            seed=int(params.get("seed", 42) or 0),
                            generate_configs=bool(params.get("generate_configs", False)),
                            branch_id=node_branch,
                        )
                    parts.append(f"{name}（分支 {node_branch}）")
                elif kind == "train":
                    parts.append(f"{name}（请在训练页加入训练池）")
                elif kind == "annotate":
                    parts.append(f"{name}（人工在画布完成）")
        except Exception as exc:  # noqa: BLE001
            self.message(f"流程执行失败：{exc}", 5000)
            return

        self.session.refresh_from_api()
        self.refresh_all()
        if parts:
            self.message("执行完成：" + "；".join(parts), 5000)
        else:
            self.message("流程中没有可自动执行的节点", 3000)
