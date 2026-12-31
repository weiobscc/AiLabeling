"""流程节点状态/串行执行/节点关系/类型过滤测试（单流程 + 标注集）。"""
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
    downstream_node_ids,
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
          params: dict | None = None) -> dict:
    return {
        "id": nid,
        "tool_id": tool_id,
        "params": dict(params or {}),
        "level": level,
        "order": order,
    }


BASE_NODES = [
    _node("n1", "image_loader", 0, 0),
    _node("n2", "preprocess_resize", 1, 0, params={"width": 320, "height": 240}),
    _node("n3", "manual_label", 2, 0, params={"annotation_set_id": "set_a"}),
    _node("n4", "export_dataset", 3, 0, params={
        "format": "yolo_det", "output_dir": "", "source_set_ids": ["set_a"],
        "merge_sources": True,
    }),
]
BASE_LINKS = [
    {"from": "n1", "to": "n2"},
    {"from": "n2", "to": "n3"},
    {"from": "n3", "to": "n4"},
]


class FakeCtrl(QObject):
    node_removed = pyqtSignal(str)
    node_params_changed = pyqtSignal(str)
    structure_changed = pyqtSignal(str)
    execute_requested = pyqtSignal(str, str)

    def __init__(self, nodes: list, links: list | None = None):
        super().__init__()
        self.nodes = list(nodes)
        self.links = list(links or [])
        self.statuses: dict = {}
        self.params_overrides: dict = {}
        self.successors: dict = {}

    def pipeline_nodes(self):
        return [dict(n, params=dict(n.get("params") or {})) for n in self.nodes]

    def pipeline(self):
        return {
            "schema_version": 3,
            "nodes": self.pipeline_nodes(),
            "links": list(self.links),
        }

    def successors_of(self, nid):
        return list(self.successors.get(str(nid), []))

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
        self.last_export_kwargs: dict = {}
        self.last_infer_kwargs: dict = {}

    def start_preprocess_task(self, project_id, node_id="", sample_ids=None, use_cache=True):
        self.calls.append(("start_preprocess_task", node_id))
        return {"id": 66, "status": "pending"}

    def get_preprocess_task(self, job_id):
        self.calls.append(("get_preprocess_task", int(job_id)))
        return {
            "id": int(job_id), "status": "success", "progress": 1.0,
            "message": "预处理完成",
            "result": {
                "node_id": "n2", "total": 1, "processed": 1,
                "failed": 0, "cached": 0, "ops": ["preprocess_resize"],
            },
        }

    def preprocess_run(self, project_id, tool_id, params, sample_ids=None, node_id=""):
        self.calls.append(("preprocess_run", tool_id, node_id))
        return {"results": []}

    def start_inference_task(self, **kwargs):
        self.last_infer_kwargs = dict(kwargs)
        self.calls.append((
            "start_inference_task", kwargs.get("node_id"),
            kwargs.get("annotation_set_id"), kwargs.get("image_source"),
        ))
        return {"id": 55, "status": "pending"}

    def get_inference_task(self, job_id):
        self.calls.append(("get_inference_task", int(job_id)))
        return {
            "id": int(job_id), "status": "success", "progress": 1.0,
            "message": "[Mock] 推理完成",
            "result": {
                "total": 1, "processed": 1, "failed": 0, "total_results": 2,
            },
            "logs": [],
        }

    def start_export_dataset_task(self, **kwargs):
        self.last_export_kwargs = dict(kwargs)
        self.calls.append(("start_export_dataset_task", kwargs.get("node_id")))
        return {"id": 77, "status": "pending"}

    def start_export_paddleocr_task(self, **kwargs):
        self.last_export_kwargs = dict(kwargs)
        self.calls.append(("start_export_paddleocr_task", kwargs.get("node_id")))
        return {"id": 78, "status": "pending"}

    def get_export_task(self, job_id):
        self.calls.append(("get_export_task", int(job_id)))
        if self.fail_export:
            return {
                "id": int(job_id), "status": "failed",
                "message": "导出磁盘已满", "result": {},
            }
        return {
            "id": int(job_id), "status": "success", "progress": 1.0,
            "message": "导出完成",
            "result": {
                "output_dir": "out", "exported_images": 1, "total_boxes": 2,
            },
        }

    def create_job(self, project_id, job_type, dataset_path, params=None, name=""):
        self.calls.append(("create_job", job_type, dataset_path, dict(params or {})))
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
            "id": int(job_id), "status": "success", "progress": 1.0,
            "message": "数据集合并完成",
            "result": {
                "output_dir": "C:/merged_ds",
                "exported_images": 2, "total_boxes": 3,
            },
            "logs": [],
        }


def test_flow_plan() -> None:
    check("串行排序：层级优先、同层从左到右",
          [n["id"] for n in sort_nodes(BASE_NODES)]
          == ["n1", "n2", "n3", "n4"])
    check("执行模式 all 选择全部节点",
          [n["id"] for n in select_execution_nodes(BASE_NODES, "all")]
          == ["n1", "n2", "n3", "n4"])
    check("执行模式 single 仅选择目标节点",
          [n["id"] for n in select_execution_nodes(BASE_NODES, "single", "n3")]
          == ["n3"])
    check("执行模式 to_node 串行选择到目标节点",
          [n["id"] for n in select_execution_nodes(BASE_NODES, "to_node", "n2")]
          == ["n1", "n2"])
    check("to_node 目标不存在返回空",
          select_execution_nodes(BASE_NODES, "to_node", "x") == [])
    check("下游节点按串行顺序计算",
          downstream_node_ids(BASE_NODES, "n2") == ["n3", "n4"]
          and downstream_node_ids(BASE_NODES, "n4") == []
          and downstream_node_ids(BASE_NODES, "missing") == [],
          str(downstream_node_ids(BASE_NODES, "n2")))


def test_tool_flow_view(app: QApplication) -> None:
    import frontend.tools_registry as tools_reg
    from frontend.ui.common.tool_flow_view import ToolFlowView

    tools_reg._load_defaults()
    view = ToolFlowView()
    pipeline = {
        "schema_version": 3,
        "nodes": BASE_NODES + [
            _node("n5", "model_infer", 2, 1, params={"annotation_set_id": "set_ai"}),
        ],
        "links": BASE_LINKS + [{"from": "n2", "to": "n5"}],
    }
    view.set_pipeline(pipeline)
    check("流程视图加载单流程节点与关系",
          view.get_node_status("n1") == ""
          and "n3" in view._nodes
          and set(view.links()) == {
              ("n1", "n2"), ("n2", "n3"), ("n3", "n4"), ("n2", "n5"),
          },
          str(view.links()))
    view.set_node_status("n2", "running", "正在预处理")
    view.set_node_status("n3", "success", "已处理 1/1")
    view.set_node_status("n5", "failed", "推理失败")
    check("节点状态写入节点对象与 tooltip",
          view._nodes["n2"].status == "running"
          and "运行中" in view._nodes["n2"].toolTip()
          and "正在预处理" in view._nodes["n2"].toolTip(),
          view._nodes["n2"].toolTip())
    check("节点状态集合包含各状态",
          view.node_statuses() == {
              "n2": "running", "n3": "success", "n5": "failed",
          },
          str(view.node_statuses()))

    add_id = view.add_tool_to_flow("manual_label", emit=False)
    node_params = view.node_params(add_id)
    p_out = view.pipeline()
    by_id = {n["id"]: n for n in p_out["nodes"]}
    check("新增标注节点自动生成 annotation_set_id 且 pipeline v3 无分支字段",
          bool(node_params.get("annotation_set_id"))
          and str(node_params["annotation_set_id"]).startswith("set_")
          and p_out.get("schema_version") == 3
          and "branches" not in p_out
          and all("branch_id" not in n for n in p_out["nodes"])
          and by_id["n3"]["params"].get("annotation_set_id") == "set_a",
          f"{node_params} / {p_out.keys()}")
    view.set_node_status(add_id, "success")
    view._remove_tool_node(view._nodes[add_id])
    check("移除节点清除其状态",
          view.get_node_status(add_id) == "")
    view.clear_node_statuses()
    check("清除全部节点状态", view.node_statuses() == {})
    view.set_pipeline(pipeline)
    check("重新加载流程清空节点状态",
          view.node_statuses() == {} and len(view.pipeline_nodes()) == 5)
    app.processEvents()


def test_tool_menu_types(app: QApplication) -> None:
    import frontend.tools_registry as tools_reg
    from frontend.ui.common.tool_flow_view import ToolFlowView

    tools_reg._load_defaults()
    view = ToolFlowView()
    view.set_pipeline({
        "schema_version": 3,
        "nodes": [
            _node("n1", "image_loader", 0, 0),
            _node("n2", "manual_label", 1, 0, params={"annotation_set_id": "set_a"}),
            _node("n3", "export_dataset", 2, 0, params={"format": "yolo_det"}),
            _node("n4", "model_train", 3, 0, params={"framework": "yolo"}),
            _node("n5", "ocr_label", 1, 1, params={"annotation_set_id": "set_b"}),
        ],
        "links": [
            {"from": "n1", "to": "n2"},
            {"from": "n1", "to": "n5"},
            {"from": "n2", "to": "n3"},
            {"from": "n3", "to": "n4"},
        ],
    })
    train_menu = view._build_tool_menu(view._nodes["n4"])
    texts = [a.text() for a in train_menu.actions()]
    next_action = next((a for a in train_menu.actions() if a.text().startswith("后一个节点：")), None)
    next_actions = next_action.menu().actions() if next_action else []
    check("训练节点无类型兼容的后继节点",
          any("没有类型兼容的节点" in a.text() and not a.isEnabled()
              for a in next_actions),
          f"{texts} / {[a.text() for a in next_actions]}")
    prev_action = next((a for a in train_menu.actions() if a.text().startswith("上一个节点：")), None)
    prev_actions = prev_action.menu().actions() if prev_action else []
    check("训练节点前驱只允许 dataset 输出（导出数据集）",
          any(a.isCheckable() and a.text() == "导出数据集" for a in prev_actions)
          and not any(a.text() == "人工标注" for a in prev_actions),
          str([a.text() for a in prev_actions]))
    manual_menu = view._build_tool_menu(view._nodes["n2"])
    m_next = next((a for a in manual_menu.actions() if a.text().startswith("后一个节点：")), None)
    m_next_actions = m_next.menu().actions() if m_next else []
    check("标注节点后继仅允许接收 annotations 的节点",
          any(a.isCheckable() and a.text() == "导出数据集" for a in m_next_actions)
          and not any(a.text() == "模型训练" for a in m_next_actions),
          str([a.text() for a in m_next_actions]))
    app.processEvents()


def test_flow_relations(app: QApplication) -> None:
    import frontend.tools_registry as tools_reg
    from frontend.ui.common.tool_flow_view import (
        ArrowItem, FIRST_LEVEL_Y, LEVEL_GAP, PARALLEL_GAP, ToolFlowView,
    )

    tools_reg._load_defaults()
    nodes = [
        _node("n1", "image_loader", 0, 0),
        _node("n2", "manual_label", 1, 0, params={"annotation_set_id": "set_a"}),
        _node("n3", "ocr_label", 1, 1, params={"annotation_set_id": "set_b"}),
        _node("n4", "export_dataset", 2, 0, params={"format": "yolo_det"}),
        _node("n5", "model_train", 3, 0, params={"framework": "yolo"}),
    ]
    view = ToolFlowView()
    view.set_pipeline({"schema_version": 3, "nodes": nodes})
    expected = {("n1", "n2"), ("n1", "n3"), ("n2", "n4"), ("n3", "n4"), ("n4", "n5")}
    check("无 links 时按层级生成兼容关系",
          set(view.links()) == expected, str(view.links()))

    def arrow_count(v) -> int:
        return len([i for i in v._scene.items() if isinstance(i, ArrowItem)])

    ocr_node = view._nodes["n3"]
    ocr_node.setPos(PARALLEL_GAP, FIRST_LEVEL_Y + LEVEL_GAP)
    view._on_node_drag_finished(ocr_node)
    check("拖拽节点后不再自动关联后续节点",
          view.successors_of("n3") == []
          and view.predecessors_of("n3") == ["n1"]
          and ("n3", "n4") not in set(view.links())
          and ("n2", "n4") in set(view.links()),
          str(view.links()))
    check("拖拽后画布箭头同步移除后续关系", arrow_count(view) == 5, str(arrow_count(view)))
    events: list = []
    view.pipeline_changed.connect(lambda: events.append("changed"))
    changed_prev = view.set_predecessors("n3", [])
    check("删除上一个节点关系后更新面板",
          changed_prev and view.predecessors_of("n3") == [] and bool(events))
    changed_next = view.set_successors("n3", ["n4"])
    check("重选后一个节点关系后更新面板",
          changed_next and view.successors_of("n3") == ["n4"]
          and ("n3", "n4") in set(view.links()))
    p_out = view.pipeline()
    links_out = {(l["from"], l["to"]) for l in p_out.get("links", [])}
    check("pipeline 序列化包含节点关系 links",
          links_out == set(view.links()), str(p_out.get("links")))
    view_menu = view._build_view_menu()
    check("空白处右键菜单包含刷新界面",
          any("刷新界面" in a.text() for a in view_menu.actions()))
    view5 = ToolFlowView()
    view5.set_pipeline({
        "schema_version": 3,
        "nodes": [
            _node("a", "image_loader", 0, 0),
            _node("b", "manual_label", 0, 1, params={"annotation_set_id": "set_a"}),
            _node("c", "ocr_label", 0, 2, params={"annotation_set_id": "set_b"}),
            _node("d", "export_dataset", 0, 3, params={"format": "yolo_det"}),
            _node("e", "model_train", 0, 4, params={"framework": "yolo"}),
        ],
        "links": [
            {"from": "a", "to": "b"}, {"from": "a", "to": "c"},
            {"from": "b", "to": "d"}, {"from": "c", "to": "d"},
            {"from": "d", "to": "e"},
        ],
    })
    view5.refresh_view()
    layers = [[n.node_id for n in lv] for lv in view5._level_nodes]
    check("刷新界面按连接关系重建串并列层级",
          layers == [["a"], ["b", "c"], ["d"], ["e"]], str(layers))
    half = PARALLEL_GAP / 2.0
    check("刷新界面纵向串行、并列横向居中",
          abs(view5._nodes["b"].pos().x() + half) < 1e-6
          and abs(view5._nodes["c"].pos().x() - half) < 1e-6
          and abs(view5._nodes["e"].pos().y() - (FIRST_LEVEL_Y + 3 * LEVEL_GAP)) < 1e-6)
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
        ws.session.samples = [
            Sample(path="C:/fake_imgs/a.png", db_id=11, annotations_loaded=True)
        ]
        ws.session.flush_pending = lambda: None
        ws.session.refresh_from_api = lambda *a, **k: refreshed.append("refresh")
        ws.refresh_all = lambda: refreshed.append("refresh_all")
        ctrl = FakeCtrl(BASE_NODES, BASE_LINKS)
        ws.attach_pipeline(ctrl)

        ok = ws.run_flow(BASE_NODES, mode="single", target_node_id="n4")
        check("单节点执行导出节点走后台导出任务",
              ok is True
              and [c[0] for c in fake_api.calls]
              == ["start_export_dataset_task", "get_export_task"]
              and ctrl.get_node_status("n4") == "success"
              and fake_api.last_export_kwargs.get("source_set_ids") == ["set_a"]
              and fake_api.last_export_kwargs.get("merge_sources") is True,
              f"{fake_api.calls} / {fake_api.last_export_kwargs}")

        fake_api.calls.clear()
        ctrl.statuses.clear()
        checked = ws.run_flow(BASE_NODES, mode="to_node", target_node_id="n2")
        check("执行到当前节点：串行执行到预处理节点",
              checked is True
              and [c[0] for c in fake_api.calls]
              == ["start_preprocess_task", "get_preprocess_task"]
              and ctrl.get_node_status("n1") == "success"
              and ctrl.get_node_status("n2") == "success"
              and ctrl.get_node_status("n3") == ""
              and ctrl.get_node_status("n4") == "",
              f"{fake_api.calls} / {ctrl.statuses}")

        fake_api.calls.clear()
        ctrl.statuses.clear()
        ok_all = ws.run_flow(BASE_NODES)
        check("全量串行执行：数据源→预处理→人工标注→导出",
              ok_all is True
              and [c[0] for c in fake_api.calls]
              == ["start_preprocess_task", "get_preprocess_task",
                  "start_export_dataset_task", "get_export_task"]
              and all(ctrl.get_node_status(n["id"]) == "success" for n in BASE_NODES),
              f"{fake_api.calls} / {ctrl.statuses}")

        fake_api.calls.clear()
        ctrl.statuses.clear()
        fake_api.fail_export = True
        ctrl.nodes = BASE_NODES + [_node("n5", "manual_label", 4, 0)]
        fail_nodes = ctrl.nodes
        ok_fail = ws.run_flow(fail_nodes)
        check("节点失败定位并停止后续节点",
              ok_fail is False
              and ctrl.get_node_status("n4") == "failed"
              and "导出磁盘已满" in ctrl.statuses["n4"][1]
              and ctrl.get_node_status("n5") == "stale"
              and any("流程执行失败于节点「导出数据集」" in m for m in messages),
              f"{ctrl.statuses} / {messages}")
        fake_api.fail_export = False

        # 推理节点：标注集与预处理图源传递
        infer_nodes = [
            _node("i1", "model_infer", 0, 0, params={
                "task": "detect", "model": "yolov8n",
                "annotation_set_id": "set_ai", "image_source": "preprocessed",
            }),
        ]
        ctrl.nodes = infer_nodes
        ctrl.statuses.clear()
        fake_api.calls.clear()
        ok_infer = ws.run_flow(infer_nodes, mode="single", target_node_id="i1")
        check("推理节点执行绑定标注集与图片源",
              ok_infer is True
              and [c[0] for c in fake_api.calls]
              == ["start_inference_task", "get_inference_task"]
              and fake_api.last_infer_kwargs.get("annotation_set_id") == "set_ai"
              and fake_api.last_infer_kwargs.get("image_source") == "preprocessed",
              f"{fake_api.calls} / {fake_api.last_infer_kwargs}")

        merge_nodes = [
            _node("m1", "merge_dataset", 0, 0, params={
                "dataset_paths": ["C:/ds1", "C:/ds2"], "output_dir": "C:/merge_out",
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
        create_call = next((c for c in fake_api.calls if c[0] == "create_job"), None)
        check("合并节点执行并把结果目录绑定到后继训练节点",
              ok_merge is True
              and [c[0] for c in fake_api.calls]
              == ["start_merge_task", "get_merge_task", "create_job"]
              and create_call is not None
              and create_call[1] == "train_yolo"
              and create_call[2] == "C:/merged_ds"
              and ctrl.get_node_status("ty") == "success",
              f"{fake_api.calls} / {ctrl.statuses}")
        ctrl.successors = {}
        check("执行成功刷新工作区", bool(refreshed))
    finally:
        fw.get_api_client = old_get_api
        if ws is not None:
            ws.deleteLater()
        app.processEvents()


def test_link_type_guards(app: QApplication) -> None:
    import frontend.tools_registry as tools_reg
    from backend.services.pipeline_service import normalize_pipeline
    from frontend.ui.common.tool_flow_view import ToolFlowView

    tools_reg._load_defaults()
    base = {
        "schema_version": 3,
        "nodes": [
            _node("n1", "image_loader", 0, 0),
            _node("n2", "manual_label", 1, 0, params={"annotation_set_id": "set_a"}),
            _node("n3", "export_dataset", 2, 0, params={"format": "yolo_det"}),
        ],
        "links": [
            {"from": "n1", "to": "n2"},
            {"from": "n2", "to": "n3"},
        ],
    }
    view = ToolFlowView()
    view.set_pipeline(base)
    new_id = view.add_tool_to_flow("preprocess_denoise", emit=False)
    p_out = view.pipeline()
    ok_norm = True
    try:
        normalize_pipeline(p_out)
    except ValueError:
        ok_norm = False
    check("追加中值去噪不会生成非法连线且流程可保存",
          bool(new_id) and ok_norm
          and all(l.get("to") != new_id for l in p_out.get("links", [])),
          str(p_out.get("links")))

    view2 = ToolFlowView()
    view2.set_pipeline(base)
    node = view2._add_after_tool(view2._nodes["n1"], "preprocess_denoise")
    p2 = view2.pipeline()
    ok_norm2 = True
    try:
        normalize_pipeline(p2)
    except ValueError:
        ok_norm2 = False
    links2 = {(l["from"], l["to"]) for l in p2.get("links", [])}
    check("在加载图片后插入中值去噪自动接入兼容链路",
          node is not None and ok_norm2
          and ("n1", node.node_id) in links2
          and (node.node_id, "n2") in links2
          and ("n2", "n3") in links2,
          str(links2))
    app.processEvents()


def main() -> int:
    app = QApplication.instance() or QApplication([])
    test_flow_plan()
    test_tool_flow_view(app)
    test_tool_menu_types(app)
    test_flow_relations(app)
    test_flow_workspace(app)
    test_link_type_guards(app)
    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
