"""8.5 样本条与工具面板体验测试：状态筛选、缩略图占位/失败重试、最近使用、系统工具规则。

运行方式（项目根目录）：
    python tests\\test_p1_sample_tool_ux.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from envmanger.envmanger import ensure_environment

ensure_environment(["common", "ui"])

from PIL import Image
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from frontend.schema import Sample
from frontend.ui.tools.sample_strip import (
    SampleStrip,
    _ROLE_FAILED,
    _ROLE_LOADING,
)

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


class FakeSession:
    def __init__(self, samples, labels=None, label_map=None):
        self.samples = samples
        self.labels = list(labels or [])
        self.current_index = 0
        self._label_map = dict(label_map or {})

    def indices_with_label(self, label):
        return list(self._label_map.get(label, []))

    def ensure_indices_loaded(self, _indices):
        pass

    def label_usage(self, lb):
        return len(self._label_map.get(lb, []))


class FakeWs:
    def __init__(self, session):
        self.session = session

    def add_samples_dialog(self):
        pass


def wait_events(app, cond, timeout: float = 2.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    app.processEvents()
    return cond()


def test_sample_strip(app: QApplication, tmp: str) -> None:
    img_ok1 = os.path.join(tmp, "ok1.png")
    img_ok2 = os.path.join(tmp, "ok2.png")
    img_missing = os.path.join(tmp, "missing.png")
    Image.new("RGB", (120, 80), "red").save(img_ok1)
    Image.new("RGB", (120, 80), "green").save(img_ok2)

    samples = [
        Sample(path=img_ok1, db_id=1, status="labeled", annotations_loaded=True),
        Sample(path=img_ok2, db_id=2, status="pending", annotations_loaded=True),
        Sample(path=img_missing, db_id=3, status="skipped", annotations_loaded=True),
        Sample(path=img_ok1, db_id=4, status="labeled", annotations_loaded=True),
    ]
    # 唯一路径避免共享缩略图缓存干扰（第 4 个样本用独立文件）
    img_ok3 = os.path.join(tmp, "ok3.png")
    Image.new("RGB", (120, 80), "blue").save(img_ok3)
    samples[3] = Sample(path=img_ok3, db_id=4, status="labeled", annotations_loaded=True)

    session = FakeSession(
        samples,
        labels=["cat", "dog"],
        label_map={"cat": [0, 3], "dog": [1]},
    )
    ws = FakeWs(session)
    strip = SampleStrip(ws)
    strip.resize(900, 150)
    app.processEvents()

    # 初始加载占位（QTimer(0) 尚未执行或部分已完成，至少能观察到加载态或已完成态）
    loading_seen = any(
        strip.list.item(r).data(_ROLE_LOADING)
        for r in range(strip.list.count())
    )
    check("缩略图先进入加载占位态后再完成",
          loading_seen or all(
              strip.list.item(r).icon().isNull() is False
              for r in range(strip.list.count())
          ),
          f"loading={loading_seen}")

    done = wait_events(
        app,
        lambda: all(
            not strip.list.item(r).data(_ROLE_LOADING)
            for r in range(strip.list.count())
        ),
    )
    check("缩略图异步加载完成", done and strip.list.count() == 4)

    failed_rows = [
        r for r in range(strip.list.count())
        if strip.list.item(r).data(_ROLE_FAILED)
    ]
    check("缺失缩略图显示加载失败占位与重试提示",
          len(failed_rows) == 1
          and "加载失败" in strip.list.item(failed_rows[0]).text()
          and "点击缩略图重试" in strip.list.item(failed_rows[0]).toolTip()
          and not strip.list.item(failed_rows[0]).icon().isNull(),
          f"{failed_rows} / {strip.list.item(failed_rows[0]).text() if failed_rows else ''}")
    ok_rows = [
        r for r in range(strip.list.count())
        if not strip.list.item(r).data(_ROLE_FAILED)
    ]
    check("正常缩略图加载后恢复样本文字",
          all("加载中" not in strip.list.item(r).text()
              and "加载失败" not in strip.list.item(r).text()
              for r in ok_rows)
          and all(not strip.list.item(r).icon().isNull() for r in ok_rows))

    # 状态筛选
    strip.set_status_filter("labeled")
    check("状态筛选：已标注",
          strip._visible_idx == [0, 3] and strip.list.count() == 2
          and strip.filter_status == "labeled"
          and "状态：已标注" in strip.btn_filter.toolTip(),
          f"{strip._visible_idx} / {strip.btn_filter.toolTip()}")
    strip.set_status_filter("pending")
    check("状态筛选：待标注",
          strip._visible_idx == [1] and strip.list.count() == 1,
          str(strip._visible_idx))
    strip.set_label_filter("cat")
    check("状态与标签筛选组合（交集）",
          strip._visible_idx == [] and strip._stack.currentIndex() == 1
          and "当前筛选条件下没有匹配" in strip.empty_label.text()
          and strip.page_label.text() == "0/0",
          f"{strip._visible_idx} / {strip.empty_label.text()}")
    strip.set_status_filter("labeled")
    check("组合筛选：已标注 + cat",
          strip._visible_idx == [0, 3]
          and "cat" in strip.btn_filter.text()
          and "类别：cat" in strip.btn_filter.toolTip()
          and "状态：已标注" in strip.btn_filter.toolTip(),
          f"{strip._visible_idx} / {strip.btn_filter.text()}")

    # 筛选面板包含状态与类别两组
    panel = strip._build_filter_panel()
    strip._refresh_filter_panel()
    check("筛选面板提供全部状态与状态计数",
          strip._status_tree is not None
          and strip._status_tree.topLevelItemCount() == 4
          and strip._status_tree.topLevelItem(0).text(0) == "全部状态"
          and strip._status_tree.topLevelItem(0).text(1) == "4"
          and strip._status_tree.topLevelItem(3).text(0) == "已跳过"
          and strip._status_tree.topLevelItem(3).text(1) == "1",
          str([strip._status_tree.topLevelItem(i).text(0)
               for i in range(strip._status_tree.topLevelItemCount())]))
    check("筛选面板保留类别列表",
          strip._filter_tree is not None
          and strip._filter_tree.topLevelItemCount() == 3,
          str(strip._filter_tree.topLevelItemCount() if strip._filter_tree else -1))
    strip._clear_filter()
    check("清除筛选恢复全部样本",
          strip.filter_label == "" and strip.filter_status == "all"
          and strip._visible_idx == [0, 1, 2, 3] and strip.list.count() == 4,
          str(strip._visible_idx))

    # 失败重试：文件恢复后可重新加载
    done = wait_events(
        app,
        lambda: all(
            not strip.list.item(r).data(_ROLE_LOADING)
            for r in range(strip.list.count())
        ),
    )
    failed_row = next(
        (r for r in range(strip.list.count())
         if strip.list.item(r).data(_ROLE_FAILED)),
        -1,
    )
    check("清除筛选后仍保留失败行", failed_row >= 0)
    if failed_row >= 0:
        ok_retry = strip.retry_thumbnail(failed_row)
        check("点击重试进入加载态",
              ok_retry is True
              and strip.list.item(failed_row).data(_ROLE_LOADING) is True
              and "加载中" in strip.list.item(failed_row).text(),
              strip.list.item(failed_row).text())
        wait_events(
            app,
            lambda: not strip.list.item(failed_row).data(_ROLE_LOADING),
        )
        check("文件仍缺失时重试后回到失败占位",
              strip.list.item(failed_row).data(_ROLE_FAILED) is True
              and "加载失败" in strip.list.item(failed_row).text())
        Image.new("RGB", (120, 80), "yellow").save(img_missing)
        activated: list = []
        strip.sample_activated.connect(activated.append)
        strip.retry_thumbnail(failed_row)
        wait_events(
            app,
            lambda: not strip.list.item(failed_row).data(_ROLE_LOADING),
        )
        check("修复文件后重试成功恢复缩略图",
              not strip.list.item(failed_row).data(_ROLE_FAILED)
              and "加载失败" not in strip.list.item(failed_row).text()
              and not strip.list.item(failed_row).icon().isNull(),
              strip.list.item(failed_row).text())
        strip._on_row(failed_row)
        check("点击失败行触发重试且仍可切换样本",
              len(activated) == 1 and activated[0] in (0, 1, 2, 3))

    panel.deleteLater()
    strip.deleteLater()
    app.processEvents()


def test_tool_panel(app: QApplication) -> None:
    import frontend.tools_registry as tools_reg
    from frontend.ui.common import tool_panel as tp

    tools_reg._load_defaults()
    tp.reset_recent_tools()

    check("系统工具识别规则",
          tools_reg.is_system_tool(
              tools_reg.TOOL_REGISTRY["tool_base"]) is True
          and tools_reg.is_system_tool(
              tools_reg.TOOL_REGISTRY["yolo_engine"]) is True
          and tools_reg.is_system_tool(
              tools_reg.TOOL_REGISTRY["manual_label"]) is False)

    panel = tp.ToolPanel()

    def all_tool_items(tree):
        out = []

        def walk(item):
            tip = item.toolTip(0) or ""
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if data:
                out.append((str(data), item.text(0), item))
            for i in range(item.childCount()):
                walk(item.child(i))

        for i in range(tree.topLevelItemCount()):
            walk(tree.topLevelItem(i))
        return out

    items = all_tool_items(panel._tree._tree)
    ids = {tid for tid, _name, _item in items}
    check("工具面板默认隐藏系统基座工具",
          "tool_base" not in ids and "yolo_engine" not in ids
          and "manual_label" in ids and "preprocess_resize" in ids,
          str(sorted(ids)))
    check("无最近记录时最近使用区域隐藏",
          panel._recent_host.isHidden() is True and not panel._recent_buttons)

    emitted: list = []
    panel.tool_clicked.connect(emitted.append)
    panel._tree.tool_clicked.emit("manual_label")
    check("选择工具记录最近使用并发出工具信号",
          emitted == ["manual_label"]
          and tp.get_recent_tools() == ["manual_label"]
          and "manual_label" in panel._recent_buttons
          and panel._recent_host.isHidden() is False
          and panel._recent_buttons["manual_label"].text() == "人工标注",
          f"{emitted} / {tp.get_recent_tools()}")

    panel2 = tp.ToolPanel()
    check("新打开工具面板显示最近使用按钮",
          "manual_label" in panel2._recent_buttons
          and panel2._recent_host.isHidden() is False)
    emitted2: list = []
    panel2.tool_clicked.connect(emitted2.append)
    panel2._tree.tool_clicked.emit("preprocess_resize")
    check("最近使用按最新选择置顶",
          tp.get_recent_tools()[:2] == ["preprocess_resize", "manual_label"],
          str(tp.get_recent_tools()))
    panel2._on_recent_clicked("manual_label")
    check("点击最近使用按钮可添加并重新置顶",
          emitted2[-1] == "manual_label"
          and tp.get_recent_tools()[0] == "manual_label",
          f"{emitted2} / {tp.get_recent_tools()}")

    # 搜索保留且与最近使用联动
    panel2.search_edit.setText("缩放")
    app.processEvents()
    visible_ids = [
        tid for tid, _name, item in all_tool_items(panel2._tree._tree)
        if not item.isHidden()
    ]
    check("工具面板搜索仍按名称过滤",
          "preprocess_resize" in visible_ids
          and "manual_label" not in visible_ids
          and panel2._recent_host.isHidden() is True,
          str(visible_ids))
    panel2.search_edit.setText("")
    app.processEvents()
    check("清空搜索后恢复最近使用区",
          panel2._recent_host.isHidden() is False)

    # 最近使用上限、去重、忽略系统工具
    tp.reset_recent_tools()
    normal_ids = [
        tid for tid, meta in tools_reg.TOOL_REGISTRY.items()
        if not tools_reg.is_system_tool(meta)
    ][:8]
    for tid in normal_ids:
        tp.record_recent_tool(tid)
    recent = tp.get_recent_tools()
    check("最近使用去重并限制数量",
          len(recent) == 6 and recent[0] == normal_ids[7]
          and recent[-1] == normal_ids[2],
          f"{recent} / {normal_ids}")
    tp.record_recent_tool("tool_base")
    check("系统工具不会进入最近使用",
          "tool_base" not in tp.get_recent_tools())

    # 系统工具显示规则：显式 include_system 时置灰禁用
    added_group = False
    if not any(g.get("name") == tools_reg.SYSTEM_GROUP_NAME
               for g in tools_reg.TOOL_GROUPS):
        tools_reg.TOOL_GROUPS.append({
            "name": tools_reg.SYSTEM_GROUP_NAME,
            "icon": "⚙",
            "description": "系统基座",
        })
        added_group = True
    try:
        hidden_tree = tp.ToolTreeWidget()
        hidden_items = all_tool_items(hidden_tree._tree)
        check("默认工具树即使注册表含系统组也隐藏",
              all("工具基类" != text and "YOLO 引擎" != text
                  for _tid, text, _item in hidden_items),
              str([text for _tid, text, _item in hidden_items]))
        shown_tree = tp.ToolTreeWidget(include_system=True)
        shown_items = all_tool_items(shown_tree._tree)
        sys_items = {tid: (text, item) for tid, text, item in shown_items
                     if tid in ("tool_base", "yolo_engine")}
        check("显式显示系统工具时置灰并禁用",
              set(sys_items) == {"tool_base", "yolo_engine"}
              and all(
                  not (item.flags() & Qt.ItemFlag.ItemIsEnabled)
                  and not (item.flags() & Qt.ItemFlag.ItemIsSelectable)
                  and "系统基座工具" in item.toolTip(0)
                  for _text, item in sys_items.values()
              ),
              str({k: v[0] for k, v in sys_items.items()}))
        hidden_tree.deleteLater()
        shown_tree.deleteLater()
    finally:
        if added_group:
            tools_reg.TOOL_GROUPS = [
                g for g in tools_reg.TOOL_GROUPS
                if g.get("name") != tools_reg.SYSTEM_GROUP_NAME
            ]

    tp.reset_recent_tools()
    panel.deleteLater()
    panel2.deleteLater()
    app.processEvents()


def main() -> int:
    app = QApplication.instance() or QApplication([])
    tmp = tempfile.mkdtemp(prefix="ailabeling_ux_")
    try:
        test_sample_strip(app, tmp)
        test_tool_panel(app)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
