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
    _node("n4", "export_yolo", 3, 0, params={"format": "yolo_det", "output_dir": ""}),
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
        return {"id": 77, "status": "pending"}

    def start_export_paddleocr_task(self, **kwargs):
        self.calls.append(("start_export_paddleocr_task", kwargs.get("branch_id")))
        return {"id": 78, "status": "pending"}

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
        _node("x2", "export_yolo", 3, 0, branch="aug"),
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
              and any("流程执行失败于节点「生成数据集」" in m for m in messages),
              f"{ctrl.statuses} / {messages}")
        fake_api.fail_export = False

        # 参数变更 / 结构变更 → 同分支下游过期，不影响上游与其他分支
        cross_nodes = BASE_NODES + [
            _node("n5", "manual_label", 4, 0),
            _node("x1", "preprocess_gray", 1, 0, branch="aug"),
            _node("x2", "export_yolo", 3, 0, branch="aug"),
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
    finally:
        fw.get_api_client = old_get_api
        if ws is not None:
            ws.deleteLater()
        app.processEvents()


def main() -> int:
    app = QApplication.instance() or QApplication([])
    test_flow_plan()
    test_tool_flow_view(app)
    test_flow_workspace(app)
    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
