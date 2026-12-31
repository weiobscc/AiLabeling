"""8.3 流程节点状态与串行执行测试：串行选择、节点状态/过期、单节点/执行到当前、失败定位。

运行方式（项目根目录）：
    python tests\\test_p1_flow_status.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from envmanger.envmanger import ensure_environment

ensure_environment(["common", "ui"])

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication

from frontend.core.flow_plan import (
    branch_node_ids,
    downstream_node_ids,
    preprocess_nodes_of_branches,
    select_execution_nodes,
    sort_nodes,
)
from frontend.schema import Sample

PASS = 0
FAIL = 0


def check(name: str, ok: bool, extra: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  — {extra}" if extra else ""))


def _node(nid: str, tool_id: str, level: int, order: int = 0,
          branch: str = "default", params: dict | None = None) -> dict:
    return {
        "id": nid,
        "tool_id": tool_id,
        "params": dict(params or {}),
        "level": level,
        "order": order,
        "branch_id": branch,
    }


BASE_NODES = [
    _node("n1", "image_loader", 0, 0),
    _node("n2", "preprocess_resize", 1, 0, params={"width": 320, "height": 240}),
    _node("n3", "model_infer", 2, 0, params={"task": "detect", "model": "yolov8n"}),
    _node("n4", "export_dataset", 3, 0, params={"format": "yolo_det", "output_dir": ""}),
]


class FakeCtrl(QObject):
    node_removed = pyqtSignal(str)
    node_params_changed = pyqtSignal(str)
    structure_changed = pyqtSignal(str)
    execute_requested = pyqtSignal(str, str)

    def __init__(self, nodes: list):
        super().__init__()
        self.nodes = list(nodes)
        self.statuses: dict = {}
        self.params_overrides: dict = {}
        self.successors: dict = {}

    def successors_of(self, nid):
        return list(self.successors.get(str(nid), []))

    def pipeline_nodes(self):
        return [dict(n, params=dict(n.get("params") or {})) for n in self.nodes]

    def node_params(self, nid):
        return dict(self.params_overrides.get(nid, {}))

    def update_node_params(self, nid, values):
        self.params_overrides.setdefault(nid, {}).update(values or {})

    def set_node_status(self, nid, status, detail=""):
        status = str(status or "")
        if status:
            self.statuses[nid] = (status, str(detail or ""))
        else:
            self.statuses.pop(nid, None)

    def get_node_status(self, nid):
        return self.statuses.get(nid, ("", ""))[0]

    def node_statuses(self):
        return {k: v[0] for k, v in self.statuses.items()}


class FakeApi:
    def __init__(self):
        self.calls: list = []
        self.fail_export = False
        self.last_export_merge = None
        self.infer_status = "success"
        self.infer_message = ""
        self.infer_job = {
            "id": 55,
            "status": "success",
            "progress": 1.0,
            "message": "[Mock] 推理完成",
            "result": {
                "total": 1, "processed": 1, "failed": 0, "total_results": 2,
            },
            "logs": [],
        }

    def preprocess_branch(self, project_id, branch_id="default", sample_ids=None, use_cache=True):
        self.calls.append(("preprocess_branch", branch_id))
        return {"branch_id": branch_id, "ops": ["preprocess_resize"], "results": []}

    def preprocess_run(self, project_id, tool_id, params, sample_ids=None, branch_id="default"):
        self.calls.append(("preprocess_run", tool_id, branch_id))
        return {"results": []}

    def start_preprocess_task(self, project_id, branch_id="default", sample_ids=None, use_cache=True):
        self.calls.append(("start_preprocess_task", branch_id))
        return {"id": 66, "status": "pending"}

    def get_preprocess_task(self, job_id):
        self.calls.append(("get_preprocess_task", int(job_id)))
        return {
            "id": int(job_id),
            "status": "success",
            "progress": 1.0,
            "message": "分支预处理完成",
            "result": {
                "branch_id": "default",
                "total": 1,
                "processed": 1,
                "failed": 0,
                "cached": 0,
                "ops": ["preprocess_resize"],
            },
        }

    def start_inference_task(self, **kwargs):
        self.calls.append((
            "start_inference_task",
            kwargs.get("node_id"),
            kwargs.get("branch_id"),
            kwargs.get("image_source"),
        ))
        return {"id": 55, "status": "pending"}

    def get_inference_task(self, job_id):
        self.calls.append(("get_inference_task", int(job_id)))
        job = dict(self.infer_job)
        job["status"] = self.infer_status
        if self.infer_status != "success":
            job["message"] = self.infer_message or "推理失败"
        return job

    def start_export_dataset_task(self, **kwargs):
        self.calls.append(("start_export_dataset_task", kwargs.get("branch_id")))
        self.last_export_merge = kwargs.get("merge_branches")
        return {"id": 77, "status": "pending"}

    def start_export_paddleocr_task(self, **kwargs):
        self.calls.append(("start_export_paddleocr_task", kwargs.get("branch_id")))
        self.last_export_merge = kwargs.get("merge_branches")
        return {"id": 78, "status": "pending"}

    def create_job(self, project_id, job_type, dataset_path, params=None, name=""):
        self.calls.append((
            "create_job", job_type, dataset_path, dict(params or {}),
        ))
        return {
            "id": 91, "name": name or f"{job_type}_1",
            "job_type": job_type, "status": "pending",
        }

    def start_merge_task(self, project_id, **kwargs):
        self.calls.append((
            "start_merge_task", tuple(kwargs.get("dataset_paths") or []),
            kwargs.get("output_dir"),
        ))
        return {"id": 88, "status": "pending"}

    def get_merge_task(self, job_id):
        self.calls.append(("get_merge_task", int(job_id)))
        return {
            "id": int(job_id),
            "status": "success",
            "progress": 1.0,
            "message": "数据集合并完成",
            "result": {
                "output_dir": "C:/merged_ds",
                "exported_images": 2,
                "total_boxes": 3,
            },
            "logs": [],
        }

    def get_export_task(self, job_id):
        self.calls.append(("get_export_task", int(job_id)))
        if self.fail_export:
            return {
                "id": int(job_id),
                "status": "failed",
                "message": "导出磁盘已满",
                "result": {},
            }
        return {
            "id": int(job_id),
            "status": "success",
            "progress": 1.0,
            "message": "导出完成",
            "result": {
                "output_dir": "out",
                "exported_images": 1,
                "total_boxes": 2,
            },
        }


def test_flow_plan() -> None:
    check("串行排序：层级优先、同层从左到右",
          [n["id"] for n in sort_nodes(BASE_NODES)]
          == ["n1", "n2", "n3", "n4"],
          str([n["id"] for n in sort_nodes(BASE_NODES)]))
    check("执行模式 all 选择全部节点",
          [n["id"] for n in select_execution_nodes(BASE_NODES, "all")]
          == ["n1", "n2", "n3", "n4"])
    check("执行模式 single 仅选择目标节点",
          [n["id"] for n in select_execution_nodes(BASE_NODES, "single", "n3")]
          == ["n3"])
    check("执行模式 to_node 串行选择到目标节点",
          [n["id"] for n in select_execution_nodes(BASE_NODES, "to_node", "n2")]
          == ["n1", "n2"])
    check("to_node 目标不存在返回空", select_execution_nodes(BASE_NODES, "to_node", "x") == [])
    check("下游节点（同分支层级/顺序之后）",
          downstream_node_ids(BASE_NODES, "n2") == ["n3", "n4"]
          and downstream_node_ids(BASE_NODES, "n4") == []
          and downstream_node_ids(BASE_NODES, "missing") == [],
          str(downstream_node_ids(BASE_NODES, "n2")))

    cross = BASE_NODES + [
        _node("x1", "preprocess_gray", 1, 0, branch="aug"),
        _node("x2", "export_dataset", 3, 0, branch="aug"),
        _node("n2b", "manual_label", 2, 1),
    ]
    check("下游节点不跨分支",
          downstream_node_ids(cross, "n2") == ["n3", "n2b", "n4"],
          str(downstream_node_ids(cross, "n2")))
    check("下游节点按分支内顺序过滤",
          downstream_node_ids(cross, "x1") == ["x2"],
          str(downstream_node_ids(cross, "x1")))
    check("按分支取节点 id",
          branch_node_ids(cross, "aug") == ["x1", "x2"]
          and branch_node_ids(cross, "default") == ["n1", "n2", "n3", "n2b", "n4"],
          str(branch_node_ids(cross, "default")))
    grouped = preprocess_nodes_of_branches(cross)
    check("预处理节点按分支归组",
          [n["id"] for n in grouped.get("default", [])] == ["n2"]
          and [n["id"] for n in grouped.get("aug", [])] == ["x1"],
          str({k: [n["id"] for n in v] for k, v in grouped.items()}))


def test_tool_flow_view(app: QApplication) -> None:
    import frontend.tools_registry as tools_reg
    from frontend.ui.common.tool_flow_view import ToolFlowView

    tools_reg._load_defaults()
    view = ToolFlowView()
    pipeline = {
        "schema_version": 2,
        "branches": [
            {"id": "default", "name": "默认分支", "labels": []},
            {"id": "aug", "name": "增强分支", "labels": []},
        ],
        "nodes": BASE_NODES + [_node("a1", "preprocess_gray", 1, 0, branch="aug")],
    }
    view.set_pipeline(pipeline)
    check("流程视图加载节点并支持状态设置",
          view.get_node_status("n1") == ""
          and "n3" in view._nodes)
    view.set_node_status("n2", "running", "正在预处理")
    view.set_node_status("n3", "success", "已处理 1/1")
    view.set_node_status("a1", "failed", "灰度转换失败")
    check("节点状态写入节点对象与 tooltip",
          view.get_node_status("n2") == "running"
          and view._nodes["n2"].status == "running"
          and "运行中" in view._nodes["n2"].toolTip()
          and "正在预处理" in view._nodes["n2"].toolTip(),
          view._nodes["n2"].toolTip())
    check("节点状态集合包含各状态",
          view.node_statuses() == {
              "n2": "running", "n3": "success", "a1": "failed",
          },
          str(view.node_statuses()))

    view.set_active_branch("aug", emit=False)
    check("切换分支后保留并应用该分支节点状态",
          "a1" in view._nodes and "n1" not in view._nodes
          and view._nodes["a1"].status == "failed"
          and view.get_node_status("n1") == "")
    view.set_active_branch("default", emit=False)
    check("切回分支后状态仍保留",
          view._nodes["n2"].status == "running"
          and view._nodes["n3"].status == "success")

    params_events: list = []
    structure_events: list = []
    exec_events: list = []
    view.node_params_changed.connect(params_events.append)
    view.structure_changed.connect(structure_events.append)
    view.execute_requested.connect(lambda m, nid: exec_events.append((m, nid)))
    view.update_node_params("n2", {"width": 640})
    check("节点参数变化发射 node_params_changed 且流程已更新",
          params_events == ["n2"]
          and any(n["id"] == "n2" and n["params"].get("width") == 640
                  for n in view.pipeline_nodes()),
          f"{params_events} / {view.pipeline_nodes()}")
    new_id = view.add_tool_to_flow("manual_label", emit=False)
    check("添加节点发射 structure_changed（当前分支）",
          bool(new_id) and structure_events and structure_events[-1] == "default",
          str(structure_events))
    view.set_node_status(new_id, "success")
    view._remove_tool_node(view._nodes[new_id])
    check("移除节点清除其状态并发射 structure_changed",
          view.get_node_status(new_id) == ""
          and len(structure_events) >= 2 and structure_events[-1] == "default")
    view.execute_requested.emit("to_node", "n3")
    check("执行请求信号可传递模式与节点",
          exec_events == [("to_node", "n3")], str(exec_events))
    view.clear_node_statuses()
    check("清除全部节点状态", view.node_statuses() == {})
    view.set_pipeline(pipeline)
    check("重新加载流程清空节点状态",
          view.node_statuses() == {} and len(view.pipeline_nodes()) == 5)
    app.processEvents()


def test_flow_relations(app: QApplication) -> None:
    import frontend.tools_registry as tools_reg
    from frontend.ui.common.tool_flow_view import (
        ArrowItem,
        FIRST_LEVEL_Y,
        LEVEL_GAP,
        PARALLEL_GAP,
        ToolFlowView,
    )

    tools_reg._load_defaults()
    nodes = [
        _node("n1", "image_loader", 0, 0),
        _node("n2", "manual_label", 1, 0),
        _node("n3", "ocr_label", 1, 1),
        _node("n4", "model_infer", 2, 0, params={"task": "detect"}),
        _node("n5", "export_dataset", 3, 0),
    ]
    view = ToolFlowView()
    view.set_pipeline({"schema_version": 2, "nodes": nodes})
    expected = {
        ("n1", "n2"), ("n1", "n3"), ("n2", "n4"), ("n3", "n4"), ("n4", "n5"),
    }
    check("旧流程无 links 时按层级兼容生成相邻关系",
          set(view.links()) == expected, str(view.links()))

    def arrow_count(v) -> int:
        return len([
            i for i in v._scene.items() if isinstance(i, ArrowItem)
        ])

    check("画布箭头数量与显式关系一致（含分组连线）",
          arrow_count(view) == len(expected) + 1, str(arrow_count(view)))

    # 拖拽并行节点：默认不再自动连接后续节点
    ocr_node = view._nodes["n3"]
    ocr_node.setPos(PARALLEL_GAP, FIRST_LEVEL_Y + LEVEL_GAP)
    view._on_node_drag_finished(ocr_node)
    check("拖拽节点后不再自动关联后续节点",
          view.successors_of("n3") == []
          and view.predecessors_of("n3") == ["n1"]
          and ("n3", "n4") not in set(view.links())
          and ("n2", "n4") in set(view.links()),
          str(view.links()))
    check("拖拽后画布箭头同步移除后续关系",
          arrow_count(view) == 5, str(arrow_count(view)))

    # 右键菜单：上一个节点 / 后一个节点（可清除、可勾选重选）
    menu = view._build_tool_menu(ocr_node)
    action_texts = [a.text() for a in menu.actions()]
    prev_action = next(
        (a for a in menu.actions() if a.text().startswith("上一个节点：")), None
    )
    next_action = next(
        (a for a in menu.actions() if a.text().startswith("后一个节点：")), None
    )
    check("节点右键菜单包含上一个节点与后一个节点",
          prev_action is not None and next_action is not None
          and "加载图片" in prev_action.text()
          and next_action.text().endswith("无"),
          str(action_texts))
    prev_actions = prev_action.menu().actions() if prev_action else []
    next_actions = next_action.menu().actions() if next_action else []
    check("关系子菜单支持清除与勾选重选",
          any("清除已选" in a.text() for a in prev_actions)
          and any(a.isCheckable() and a.text() == "加载图片" and a.isChecked()
                  for a in prev_actions)
          and any(a.isCheckable() and a.text() == "模型推理" and not a.isChecked()
                  for a in next_actions),
          f"{[a.text() for a in prev_actions]} / {[a.text() for a in next_actions]}")

    # 删除 / 重选关系并同步面板与保存结构
    events: list = []
    view.pipeline_changed.connect(lambda: events.append("changed"))
    changed_prev = view.set_predecessors("n3", [])
    check("删除上一个节点关系后更新面板",
          changed_prev is True
          and view.predecessors_of("n3") == []
          and ("n1", "n3") not in set(view.links())
          and bool(events)
          and arrow_count(view) == 4,
          f"{view.links()} / {events} / {arrow_count(view)}")
    events.clear()
    changed_next = view.set_successors("n3", ["n4"])
    check("重选后一个节点关系后更新面板",
          changed_next is True
          and view.successors_of("n3") == ["n4"]
          and ("n3", "n4") in set(view.links())
          and bool(events)
          and arrow_count(view) == 5,
          f"{view.links()} / {events} / {arrow_count(view)}")
    view.set_predecessors("n3", ["n2"])
    check("重选上一个节点关系生效",
          view.predecessors_of("n3") == ["n2"]
          and ("n2", "n3") in set(view.links()),
          str(view.links()))

    p_out = view.pipeline()
    links_out = {(l["from"], l["to"]) for l in p_out.get("links", [])}
    check("pipeline 序列化包含节点关系 links",
          links_out == set(view.links()) and len(links_out) == 5,
          str(p_out.get("links")))
    view2 = ToolFlowView()
    view2.set_pipeline(p_out)
    check("重新加载 pipeline 保留节点关系",
          set(view2.links()) == links_out
          and view2.predecessors_of("n3") == ["n2"]
          and view2.successors_of("n3") == ["n4"],
          str(view2.links()))

    # 并列添加默认继承前驱，不连接后续节点
    view3 = ToolFlowView()
    view3.set_pipeline({
        "schema_version": 2,
        "nodes": [
            _node("a", "image_loader", 0, 0),
            _node("b", "manual_label", 1, 0),
            _node("c", "model_infer", 2, 0),
        ],
    })
    new_node = view3._add_parallel_tool(view3._nodes["b"], "ocr_label")
    check("并列添加节点不自动连接后续节点",
          new_node is not None
          and view3.predecessors_of(new_node.node_id) == ["a"]
          and view3.successors_of(new_node.node_id) == []
          and ("b", "c") in set(view3.links()),
          str(view3.links()))

    # 空白右键刷新界面：重新对齐节点、重绘连线并清除拖拽混乱
    view_menu = view3._build_view_menu()
    view_menu_texts = [a.text() for a in view_menu.actions()]
    check("空白处右键菜单包含刷新界面",
          any("刷新界面" in t for t in view_menu_texts),
          str(view_menu_texts))
    if new_node is not None:
        half_gap = PARALLEL_GAP / 2.0
        view3._nodes["b"].setPos(777, 666)
        new_node.setPos(-333, 999)
        view3._nodes["b"].setSelected(True)
        view3.refresh_view()
        check("刷新界面按连接关系整理串并行节点布局并清除选中",
              abs(view3._nodes["b"].pos().x() + half_gap) < 1e-6
              and abs(view3._nodes["b"].pos().y() - (FIRST_LEVEL_Y + LEVEL_GAP)) < 1e-6
              and abs(new_node.pos().x() - half_gap) < 1e-6
              and abs(new_node.pos().y() - (FIRST_LEVEL_Y + LEVEL_GAP)) < 1e-6
              and abs(view3._nodes["c"].pos().x() - 0.0) < 1e-6
              and abs(view3._nodes["c"].pos().y() - (FIRST_LEVEL_Y + 2 * LEVEL_GAP)) < 1e-6
              and not view3._nodes["b"].isSelected(),
              f"{view3._nodes['b'].pos()} / {new_node.pos()} / {view3._nodes['c'].pos()}")

    # 菱形串并关系：A→B/C→D→E，即使原层级混乱也按连接重新分层
    view5 = ToolFlowView()
    view5.set_pipeline({
        "schema_version": 2,
        "nodes": [
            _node("a", "image_loader", 0, 0),
            _node("b", "manual_label", 0, 1),
            _node("c", "ocr_label", 0, 2),
            _node("d", "model_infer", 0, 3, params={"task": "detect"}),
            _node("e", "export_dataset", 0, 4),
        ],
        "links": [
            {"from": "a", "to": "b"},
            {"from": "a", "to": "c"},
            {"from": "b", "to": "d"},
            {"from": "c", "to": "d"},
            {"from": "d", "to": "e"},
        ],
    })
    view5.refresh_view()
    half_gap = PARALLEL_GAP / 2.0
    layers_after = [
        [n.node_id for n in level] for level in view5._level_nodes
    ]
    check("刷新界面按连接关系重建串并列层级",
          layers_after == [["a"], ["b", "c"], ["d"], ["e"]],
          str(layers_after))
    check("刷新界面纵向串行分层、横向并列居中排布",
          abs(view5._nodes["a"].pos().x() - 0.0) < 1e-6
          and abs(view5._nodes["a"].pos().y() - FIRST_LEVEL_Y) < 1e-6
          and abs(view5._nodes["b"].pos().x() + half_gap) < 1e-6
          and abs(view5._nodes["c"].pos().x() - half_gap) < 1e-6
          and abs(view5._nodes["b"].pos().y() - (FIRST_LEVEL_Y + LEVEL_GAP)) < 1e-6
          and abs(view5._nodes["c"].pos().y() - (FIRST_LEVEL_Y + LEVEL_GAP)) < 1e-6
          and abs(view5._nodes["d"].pos().y() - (FIRST_LEVEL_Y + 2 * LEVEL_GAP)) < 1e-6
          and abs(view5._nodes["e"].pos().y() - (FIRST_LEVEL_Y + 3 * LEVEL_GAP)) < 1e-6,
          f"{view5._nodes['a'].pos()} / {view5._nodes['b'].pos()} / "
          f"{view5._nodes['c'].pos()} / {view5._nodes['d'].pos()} / "
          f"{view5._nodes['e'].pos()}")
    levels_pipe = {
        n["id"]: (n["level"], n["order"]) for n in view5.pipeline()["nodes"]
    }
    check("刷新后的串并层级同步写入 pipeline",
          levels_pipe == {
              "a": (0, 0), "b": (1, 0), "c": (1, 1),
              "d": (2, 0), "e": (3, 0),
          },
          str(levels_pipe))

    # 分支间关系连线互不干扰，切分支/切回可保留
    view4 = ToolFlowView()
    view4.set_pipeline({
        "schema_version": 2,
        "branches": [
            {"id": "default", "name": "默认分支", "labels": []},
            {"id": "aug", "name": "增强分支", "labels": []},
        ],
        "nodes": [
            _node("d1", "image_loader", 0, 0),
            _node("d2", "manual_label", 1, 0),
            _node("a1", "image_loader", 0, 0, branch="aug"),
            _node("a2", "manual_label", 1, 0, branch="aug"),
        ],
        "links": [
            {"from": "d1", "to": "d2"},
            {"from": "a1", "to": "a2"},
        ],
    })
    default_links = set(view4.links())
    view4.set_active_branch("aug", emit=False)
    aug_links = set(view4.links())
    view4.set_active_branch("default", emit=False)
    p_branch = view4.pipeline()
    all_links = {(l["from"], l["to"]) for l in p_branch.get("links", [])}
    check("分支切换保留各自节点关系并合并保存",
          default_links == {("d1", "d2")}
          and aug_links == {("a1", "a2")}
          and set(view4.links()) == {("d1", "d2")}
          and all_links == {("d1", "d2"), ("a1", "a2")},
          f"{default_links} / {aug_links} / {all_links}")
    app.processEvents()


def test_flow_workspace(app: QApplication) -> None:
    import frontend.tools_registry as tools_reg
    import frontend.ui.parts.flow_workspace as fw

    tools_reg._load_defaults()
    old_get_api = fw.get_api_client
    fake_api = FakeApi()
    fw.get_api_client = lambda: fake_api
    ws = None
    try:
        ws = fw.FlowWorkspace()
        messages: list = []
        ws.sig_message.connect(lambda text, _ms: messages.append(text))
        refreshed: list = []
        ws.session.project_id = 9
        ws.session.folder = "C:/fake_imgs"
        ws.session.active_branch = "default"
        ws.session.samples = [
            Sample(path="C:/fake_imgs/a.png", db_id=11, annotations_loaded=True)
        ]
        ws.session.flush_pending = lambda: None
        ws.session.refresh_from_api = lambda *a, **k: refreshed.append("refresh")
        ws.refresh_all = lambda: refreshed.append("refresh_all")
        ctrl = FakeCtrl(BASE_NODES)
        ws.attach_pipeline(ctrl)

        # 单节点执行：只执行目标推理节点（走后台推理任务，而不是同步接口）
        ok = ws.run_flow(BASE_NODES, mode="single", target_node_id="n3")
        check("单节点执行仅运行目标节点并走后台推理任务",
              ok is True
              and [c[0] for c in fake_api.calls]
              == ["start_inference_task", "get_inference_task"]
              and ctrl.get_node_status("n3") == "success"
              and ctrl.get_node_status("n2") == "",
              f"{fake_api.calls} / {ctrl.statuses}")
        check("单节点执行成功详情包含结果统计并刷新",
              "结果 2 条" in ctrl.statuses["n3"][1]
              and refreshed,
              f"{ctrl.statuses.get('n3')} / {refreshed}")

        # 执行到当前：n2（image_loader + preprocess_resize）不执行推理/导出
        fake_api.calls.clear()
        ctrl.statuses.clear()
        messages.clear()
        checked = ws.run_flow(BASE_NODES, mode="to_node", target_node_id="n2")
        check("执行到当前节点：串行执行到目标节点为止",
              checked is True
              and [c[0] for c in fake_api.calls]
              == ["start_preprocess_task", "get_preprocess_task"]
              and ctrl.get_node_status("n1") == "success"
              and ctrl.get_node_status("n2") == "success"
              and ctrl.get_node_status("n3") == ""
              and ctrl.get_node_status("n4") == "",
              f"{fake_api.calls} / {ctrl.statuses}")
        check("执行到当前提示串行语义",
              any("串行执行到节点" in m for m in messages), str(messages))

        # 全量串行执行：源 → 预处理链 → 推理任务 → 导出
        fake_api.calls.clear()
        ctrl.statuses.clear()
        messages.clear()
        ok_all = ws.run_flow(BASE_NODES)
        check("全量执行按串行顺序执行并全部成功",
              ok_all is True
              and [c[0] for c in fake_api.calls]
              == ["start_preprocess_task", "get_preprocess_task",
                  "start_inference_task", "get_inference_task",
                  "start_export_dataset_task", "get_export_task"]
              and all(ctrl.get_node_status(n["id"]) == "success" for n in BASE_NODES),
              f"{fake_api.calls} / {ctrl.statuses}")
        check("全量完成消息说明串行执行",
              any("执行完成（串行）" in m for m in messages), str(messages))

        # 失败定位：导出节点失败 → 节点标记 failed，后续节点不执行并标记过期
        fake_api.calls.clear()
        ctrl.statuses.clear()
        messages.clear()
        ctrl.nodes = BASE_NODES + [_node("n5", "manual_label", 4, 0)]
        fake_api.fail_export = True
        fail_nodes = ctrl.nodes
        ok_fail = ws.run_flow(fail_nodes)
        check("节点失败时准确定位并停止后续节点",
              ok_fail is False
              and ctrl.get_node_status("n4") == "failed"
              and "导出磁盘已满" in ctrl.statuses["n4"][1]
              and ctrl.get_node_status("n5") == "stale"
              and "未执行" in ctrl.statuses["n5"][1]
              and any("流程执行失败于节点「导出数据集」" in m for m in messages),
              f"{ctrl.statuses} / {messages}")
        fake_api.fail_export = False

        # 参数变更 / 结构变更 → 同分支下游过期，不影响上游与其他分支
        cross_nodes = BASE_NODES + [
            _node("n5", "manual_label", 4, 0),
            _node("x1", "preprocess_gray", 1, 0, branch="aug"),
            _node("x2", "export_dataset", 3, 0, branch="aug"),
        ]
        ctrl.nodes = cross_nodes
        ctrl.statuses.clear()
        for n in cross_nodes:
            ctrl.set_node_status(n["id"], "success", "完成")
        ctrl.node_params_changed.emit("n2")
        check("节点参数变化使该节点及同分支下游过期",
              ctrl.get_node_status("n1") == "success"
              and ctrl.get_node_status("n2") == "stale"
              and ctrl.get_node_status("n3") == "stale"
              and ctrl.get_node_status("n4") == "stale"
              and ctrl.get_node_status("n5") == "stale"
              and ctrl.get_node_status("x1") == "success"
              and ctrl.get_node_status("x2") == "success",
              str(ctrl.statuses))

        ctrl.statuses.clear()
        ctrl.set_node_status("n1", "success")
        ctrl.set_node_status("n2", "success")
        ctrl.set_node_status("x1", "success")
        ctrl.structure_changed.emit("aug")
        check("分支结构变化只使该分支节点过期",
              ctrl.get_node_status("x1") == "stale"
              and ctrl.get_node_status("n1") == "success"
              and ctrl.get_node_status("n2") == "success",
              str(ctrl.statuses))

        # 单节点重跑后下游未包含节点过期
        ctrl.statuses.clear()
        ctrl.nodes = BASE_NODES
        for n in BASE_NODES:
            ctrl.set_node_status(n["id"], "success", "完成")
        fake_api.calls.clear()
        ok_rerun = ws.run_flow(BASE_NODES, mode="single", target_node_id="n2")
        check("单节点重跑后下游未执行节点标记过期",
              ok_rerun is True
              and ctrl.get_node_status("n2") == "success"
              and ctrl.get_node_status("n3") == "stale"
              and ctrl.get_node_status("n4") == "stale"
              and ctrl.get_node_status("n1") == "success",
              str(ctrl.statuses))

        # 右键菜单执行请求信号接入工作区
        fake_api.calls.clear()
        ctrl.statuses.clear()
        ctrl.execute_requested.emit("single", "n4")
        check("流程视图执行请求信号触发后台执行",
              any(c[0] == "start_export_dataset_task" for c in fake_api.calls)
              and ctrl.get_node_status("n4") == "success",
              f"{fake_api.calls} / {ctrl.statuses}")

        # 统一导出工具：PaddleOCR 格式路由到 paddleocr 导出任务
        ocr_nodes = [
            _node("e1", "export_dataset", 0, 0,
                  params={"format": "paddleocr_rec", "merge_branches": True}),
        ]
        ctrl.nodes = ocr_nodes
        fake_api.calls.clear()
        ctrl.statuses.clear()
        ok_ocr_exp = ws.run_flow(ocr_nodes, mode="single", target_node_id="e1")
        check("统一导出工具按格式路由 PaddleOCR 导出任务",
              ok_ocr_exp is True
              and [c[0] for c in fake_api.calls]
              == ["start_export_paddleocr_task", "get_export_task"]
              and ctrl.get_node_status("e1") == "success"
              and fake_api.last_export_merge is True,
              f"{fake_api.calls} / {ctrl.statuses} / {fake_api.last_export_merge}")

        # 统一训练工具：执行即提交训练池任务（YOLO / PaddleOCR 映射）
        train_nodes = [
            _node("t1", "model_train", 0, 0, params={
                "framework": "paddleocr", "model": "PP-OCRv5",
                "epochs": 3, "batch": 4, "dataset_path": "C:/fake_ds",
                "mock": True,
            }),
        ]
        ctrl.nodes = train_nodes
        fake_api.calls.clear()
        ctrl.statuses.clear()
        ok_train = ws.run_flow(train_nodes, mode="single", target_node_id="t1")
        train_call = next(
            (c for c in fake_api.calls if c[0] == "create_job"), None
        )
        check("统一训练工具按框架提交任务到训练池",
              ok_train is True
              and train_call is not None
              and train_call[1] == "train_paddleocr"
              and train_call[2] == "C:/fake_ds"
              and ctrl.get_node_status("t1") == "success"
              and "已加入训练池" in ctrl.statuses["t1"][1],
              f"{fake_api.calls} / {ctrl.statuses}")

        # 未配置数据集时执行训练节点失败并提示
        train_no_ds = [
            _node("t2", "model_train", 0, 0, params={"framework": "yolo"}),
        ]
        ctrl.nodes = train_no_ds
        ctrl.statuses.clear()
        ok_train_fail = ws.run_flow(train_no_ds, mode="single", target_node_id="t2")
        check("训练节点缺少数据集时失败并给出提示",
              ok_train_fail is False
              and ctrl.get_node_status("t2") == "failed"
              and "数据集" in ctrl.statuses["t2"][1],
              str(ctrl.statuses))

        # 数据集合并节点：执行后台合并，并把结果目录自动绑定到后继训练节点
        merge_nodes = [
            _node("m1", "merge_dataset", 0, 0, params={
                "dataset_paths": ["C:/ds1", "C:/ds2"],
                "output_dir": "C:/merge_out",
            }),
            _node("ty", "model_train", 1, 0, params={
                "framework": "yolo", "dataset_path": "",
            }),
        ]
        ctrl.nodes = merge_nodes
        ctrl.successors = {"m1": ["ty"]}
        fake_api.calls.clear()
        ctrl.statuses.clear()
        ok_merge = ws.run_flow(merge_nodes)
        create_call = next(
            (c for c in fake_api.calls if c[0] == "create_job"), None
        )
        check("合并节点执行并把合并结果目录绑定到后继训练节点",
              ok_merge is True
              and [c[0] for c in fake_api.calls]
              == ["start_merge_task", "get_merge_task", "create_job"]
              and ctrl.get_node_status("m1") == "success"
              and "合并完成" in ctrl.statuses["m1"][1]
              and create_call is not None
              and create_call[1] == "train_yolo"
              and create_call[2] == "C:/merged_ds"
              and ctrl.get_node_status("ty") == "success"
              and "已加入训练池" in ctrl.statuses["ty"][1],
              f"{fake_api.calls} / {ctrl.statuses}")
        ctrl.successors = {}
    finally:
        fw.get_api_client = old_get_api
        if ws is not None:
            ws.deleteLater()
        app.processEvents()


def main() -> int:
    app = QApplication.instance() or QApplication([])
    test_flow_plan()
    test_tool_flow_view(app)
    test_flow_relations(app)
    test_flow_workspace(app)
    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
