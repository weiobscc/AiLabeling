"""P1 画布能力测试（离屏）：OBB / 关键点 / 分类 / 多边形插点删点吸附 / 复制。

运行方式（项目根目录）：
    python tests\\test_p1_canvas.py
"""
from __future__ import annotations

import os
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
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from frontend.schema import Annotation, Sample
from frontend.ui.tools.annotate_page import AnnotatePage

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
    def __init__(self, sample):
        self.samples = [sample]
        self.labels = ["object", "cat"]
        self.current_index = 0
        self._sample = sample
        self.duplicates = 0

    def current(self):
        return self._sample

    def step(self, _d):
        return False

    def label_usage(self, _lb):
        return 0

    def label_usages(self):
        return {lb: 1 for lb in self.labels}

    def indices_with_label(self, _lb):
        return [0]

    def has_manual(self, _sm):
        return True

    def collect_labels(self):
        pass

    def observe_labels(self, _labels):
        pass

    def add_manual(self, sample, label, rect):
        return self.add_manual_annotation(sample, label, list(rect), "rect")

    def add_manual_annotation(self, sample, label, coords, ann_type="rect", text=""):
        ann = Annotation.new(label=label, coords=coords, ann_type=ann_type, text=text)
        sample.annotations.append(ann)
        return ann

    def update_annotation(self, sample, annotation, coords):
        for i, a in enumerate(sample.annotations):
            if a.ann_id == annotation.ann_id:
                data = a.to_dict()
                data["coords"] = list(coords)
                if data.get("producer") != "manual":
                    data["producer"] = "manual"
                    data["locked"] = False
                sample.annotations[i] = Annotation.from_dict(data)
                return True
        return False

    def adopt_auto(self, sample):
        count = 0
        for i, a in enumerate(sample.annotations):
            if a.producer != "manual":
                data = a.to_dict()
                data["producer"] = "manual"
                data["locked"] = False
                sample.annotations[i] = Annotation.from_dict(data)
                count += 1
        self.adopted = getattr(self, "adopted", 0) + count
        return count

    def adopt_auto_all(self):
        return self.adopt_auto(self._sample)

    def replace_annotation_geometry(self, sample, ann, coords, ann_type="poly"):
        for i, a in enumerate(sample.annotations):
            if a.ann_id == ann.ann_id:
                data = a.to_dict()
                data["coords"] = list(coords)
                data["type"] = ann_type
                if data.get("producer") != "manual":
                    data["producer"] = "manual"
                    data["locked"] = False
                sample.annotations[i] = Annotation.from_dict(data)
                return True
        return False

    def update_annotation_text(self, _sample, _ann, _text):
        return False

    def duplicate_annotation(self, sample, ann, offset=10.0):
        self.duplicates += 1
        coords = ann.coords or []
        if coords and isinstance(coords[0], (list, tuple)):
            nc = [[p[0] + offset, p[1] + offset] for p in coords]
        elif len(coords) >= 4:
            nc = [coords[0] + offset, coords[1] + offset,
                  coords[2] + offset, coords[3] + offset]
        else:
            nc = list(coords)
        new_ann = Annotation.new(label=ann.label, coords=nc, ann_type=ann.type, text=ann.text)
        sample.annotations.append(new_ann)
        return new_ann

    def delete_annotation(self, sample, ann):
        sample.annotations = [a for a in sample.annotations if a.ann_id != ann.ann_id]
        return True


class FakeWs:
    def __init__(self, session):
        self.session = session
        self.page = None

    def set_current_sample_index(self, _idx):
        pass

    def refresh_all(self):
        if self.page is not None:
            self.page.refresh()

    def message(self, _msg, _ms=2000):
        pass

    def add_samples_dialog(self):
        pass

    def update_active_node_params(self, _params):
        pass


def make_page(img: str, annotations: list):
    sample = Sample(
        path=img, db_id=1, width=640, height=480,
        annotations=annotations, annotations_loaded=True,
    )
    sess = FakeSession(sample)
    ws = FakeWs(sess)
    page = AnnotatePage(ws)
    ws.page = page
    page.resize(1000, 760)
    page.show()
    QApplication.processEvents()
    return page, sess, sample


def main() -> int:
    app = QApplication.instance() or QApplication([])
    tmp = tempfile.mkdtemp(prefix="ailabeling_p1_canvas_")
    img = os.path.join(tmp, "t.png")
    Image.new("RGB", (640, 480), "white").save(img)

    page, sess, sample = make_page(img, [])
    canvas = page.canvas
    for tid in ("obb", "keypoint", "cls"):
        check(f"工具按钮启用：{tid}",
              tid in page._tool_btns and page._tool_btns[tid].isEnabled())

    # OBB
    page.label_combo.setCurrentText("cat")
    page.set_active_tool("obb")
    app.processEvents()
    for ix, iy in ((100, 100), (300, 120), (280, 200), (80, 180)):
        wp = canvas._i2w(QPointF(ix, iy))
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, wp.toPoint())
    app.processEvents()
    obb = sample.annotations[-1]
    check("OBB 生成旋转框 4 角点",
          obb.type == "obb" and obb.label == "cat" and len(obb.coords) == 4, str(obb))

    # 关键点
    page.label_combo.setCurrentText("cat")
    page.set_active_tool("keypoint")
    app.processEvents()
    for ix, iy in ((150, 150), (220, 180)):
        wp = canvas._i2w(QPointF(ix, iy))
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, wp.toPoint())
    QTest.keyClick(canvas, Qt.Key.Key_Return)
    app.processEvents()
    kp = sample.annotations[-1]
    check("关键点 Enter 完成并保存 2 点",
          kp.type == "keypoint" and len(kp.coords) == 2, str(kp))

    # 分类
    page.label_combo.setCurrentText("cat")
    page.set_active_tool("cls")
    app.processEvents()
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, canvas.rect().center())
    app.processEvents()
    cls_anns = [a for a in sample.annotations if a.type == "cls"]
    check("分类标注保存标签且无坐标",
          len(cls_anns) == 1 and cls_anns[0].label == "cat" and cls_anns[0].coords == [],
          str(cls_anns))

    # 吸附
    snapped = canvas._snap_point(QPointF(2.0, 2.0))
    check("落点吸附图像角点",
          abs(snapped.x()) < 1e-6 and abs(snapped.y()) < 1e-6,
          f"{snapped.x()},{snapped.y()}")

    # 多边形插点 / 删点 / 复制（单独样本避免与 OBB 重叠）
    poly = Annotation.new(
        label="object", coords=[[100, 100], [300, 100], [300, 300], [100, 300]],
        ann_type="poly",
    )
    page2, sess2, sample2 = make_page(img, [poly])
    c2 = page2.canvas
    page2.set_active_tool("select")
    app.processEvents()
    mid = c2._i2w(QPointF(200, 100))
    QTest.mouseClick(c2, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, mid.toPoint())
    app.processEvents()
    QTest.mouseDClick(c2, Qt.MouseButton.LeftButton,
                      Qt.KeyboardModifier.NoModifier, mid.toPoint())
    app.processEvents()
    poly_now = next(a for a in sample2.annotations if a.ann_id == poly.ann_id)
    check("双击多边形边插入顶点", len(poly_now.coords) == 5, str(poly_now.coords))

    vtx = poly_now.coords[1]
    wp = c2._i2w(QPointF(vtx[0], vtx[1]))
    QTest.mousePress(c2, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.AltModifier, wp.toPoint())
    QTest.mouseRelease(c2, Qt.MouseButton.LeftButton,
                       Qt.KeyboardModifier.AltModifier, wp.toPoint())
    app.processEvents()
    poly_now = next(a for a in sample2.annotations if a.ann_id == poly.ann_id)
    check("Alt+点击多边形顶点删除", len(poly_now.coords) == 4, str(poly_now.coords))

    before = len(sample2.annotations)
    QTest.keyClick(c2, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    check("Ctrl+D 复制上一个标注",
          len(sample2.annotations) == before + 1 and sess2.duplicates == 1,
          f"{len(sample2.annotations)} / {sess2.duplicates}")

    # AI 标注人工微调（人工标注页可编辑，修改后转为 manual）
    ai_ann = Annotation.new(
        label="cat", coords=[100, 100, 300, 250],
        producer="auto:model_infer:n1:detect:mock", ann_type="rect",
        locked=True, confidence=0.8,
    )
    page3, sess3, sample3 = make_page(img, [ai_ann])
    app.processEvents()
    check("AI 标注在人工页可编辑",
          len(page3.canvas._overlays) == 1
          and page3.canvas._editable(page3.canvas._overlays[0]))
    page3.set_active_tool("select")
    app.processEvents()
    c3 = page3.canvas
    start = c3._i2w(QPointF(200, 175))
    end = c3._i2w(QPointF(230, 195))
    QTest.mousePress(c3, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, start.toPoint())
    QTest.mouseMove(c3, end.toPoint())
    QTest.mouseRelease(c3, Qt.MouseButton.LeftButton,
                       Qt.KeyboardModifier.NoModifier, end.toPoint())
    app.processEvents()
    moved = sample3.annotations[0]
    check("拖动 AI 标注后转为人工标注",
          moved.producer == "manual" and not moved.locked
          and moved.coords != [100, 100, 300, 250], str(moved))

    ai2 = Annotation.new(
        label="dog", coords=[60, 60, 180, 180],
        producer="auto:model_infer:n2:detect:mock", ann_type="rect",
        locked=True, confidence=0.6,
    )
    page4, sess4, sample4 = make_page(img, [ai2])
    app.processEvents()
    check("人工标注页提供采纳 AI 按钮",
          hasattr(page4, "btn_adopt") and hasattr(page4, "btn_adopt_all"))
    page4._on_adopt_current()
    app.processEvents()
    check("采纳本张 AI 按钮转为人工",
          all(a.producer == "manual" and not a.locked for a in sample4.annotations)
          and getattr(sess4, "adopted", 0) == 1, str(sample4.annotations))

    ai3 = Annotation.new(
        label="bird", coords=[100, 100, 300, 250],
        producer="auto:model_infer:n3:detect:mock", ann_type="rect",
        locked=True, confidence=0.7,
    )
    page5, sess5, sample5 = make_page(img, [ai3])
    page5.set_active_tool("eraser")
    app.processEvents()
    c5 = page5.canvas
    QTest.mouseClick(c5, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier,
                     c5._i2w(QPointF(200, 175)).toPoint())
    app.processEvents()
    check("橡皮擦可删除 AI 标注", len(sample5.annotations) == 0,
          str(sample5.annotations))

    # 标签选择链路：右侧「标注」与「标签管理」均能切换新框默认标签
    page_labels, sess_labels, sample_labels = make_page(img, [])
    app.processEvents()
    label_rows = [
        page_labels.label_list.item(i).text()
        for i in range(page_labels.label_list.count())
    ]
    check("右侧标注列表包含未使用标签",
          page_labels.label_list.count() == 2 and any("cat" in t for t in label_rows),
          str(label_rows))
    cat_item = next(
        page_labels.label_list.item(i)
        for i in range(page_labels.label_list.count())
        if page_labels.label_list.item(i).data(Qt.ItemDataRole.UserRole) == "cat"
    )
    QTest.mouseClick(
        page_labels.label_list.viewport(), Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        page_labels.label_list.visualItemRect(cat_item).center(),
    )
    app.processEvents()
    check("点击右侧类别行切换默认标签",
          page_labels.label_combo.currentText() == "cat",
          page_labels.label_combo.currentText())
    page_labels.set_active_tool("rect")
    app.processEvents()
    c_labels = page_labels.canvas
    p1 = c_labels._i2w(QPointF(120, 120))
    p2 = c_labels._i2w(QPointF(240, 200))
    QTest.mousePress(c_labels, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, p1.toPoint())
    QTest.mouseMove(c_labels, p2.toPoint())
    QTest.mouseRelease(c_labels, Qt.MouseButton.LeftButton,
                       Qt.KeyboardModifier.NoModifier, p2.toPoint())
    app.processEvents()
    check("绘制新框使用所选标签",
          bool(sample_labels.annotations)
          and sample_labels.annotations[-1].label == "cat"
          and any(o.label == "cat" for o in c_labels._overlays),
          str([(a.label, o.label) for a, o in zip(sample_labels.annotations, c_labels._overlays)]))
    obj_item = next(
        page_labels.manage_list.item(i)
        for i in range(page_labels.manage_list.count())
        if page_labels.manage_list.item(i).data(Qt.ItemDataRole.UserRole) == "object"
    )
    row_widget = page_labels.manage_list.itemWidget(obj_item)
    QTest.mouseClick(row_widget, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, row_widget.rect().center())
    app.processEvents()
    check("标签管理点击标签切换默认标签",
          page_labels.label_combo.currentText() == "object" and obj_item.isSelected(),
          page_labels.label_combo.currentText())

    # SAM 交互式辅助：提示点/框 → 生成多边形 / 精修选中标注
    class FakeApi:
        def __init__(self):
            self.calls = []

        def sam_segment(self, sample_id, model="sam2_tiny", points=None, box=None):
            self.calls.append((model, points or [], box))
            return {
                "polygon": [[120, 100], [280, 110], [290, 230], [130, 240]],
                "bbox": [120, 100, 290, 240], "confidence": 0.9,
                "model": model, "engine": "mock",
            }

    import frontend.ui.tools.annotate_page as ap_mod
    orig_get_api = ap_mod.get_api_client
    fake_api = FakeApi()

    page6, sess6, sample6 = make_page(img, [])
    check("人工标注页提供 SAM 工具与 AI 辅助入口",
          "sam" in page6._tool_btns and page6._tool_btns["sam"].isEnabled()
          and hasattr(page6, "btn_sam_generate")
          and hasattr(page6, "sam_model_combo"),
          str(page6._tool_btns.keys()))
    page6.set_active_tool("sam")
    app.processEvents()
    c6 = page6.canvas
    QTest.mouseClick(c6, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     c6._i2w(QPointF(200, 175)).toPoint())
    app.processEvents()
    prompts = c6.sam_prompts()
    check("SAM 点提示记录正样本点",
          len(prompts["points"]) == 1 and prompts["points"][0][2] == 1
          and abs(prompts["points"][0][0] - 200) < 2
          and abs(prompts["points"][0][1] - 175) < 2, str(prompts))
    QTest.mouseClick(c6, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier,
                     c6._i2w(QPointF(260, 200)).toPoint())
    app.processEvents()
    prompts = c6.sam_prompts()
    check("SAM 负样本点标签为 0",
          len(prompts["points"]) == 2 and prompts["points"][1][2] == 0, str(prompts))
    s_pos = c6._i2w(QPointF(100, 100))
    e_pos = c6._i2w(QPointF(300, 220))
    QTest.mousePress(c6, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     s_pos.toPoint())
    QTest.mouseMove(c6, e_pos.toPoint())
    QTest.mouseRelease(c6, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       e_pos.toPoint())
    app.processEvents()
    prompts = c6.sam_prompts()
    check("SAM 拖框提示记录框并清空点",
          prompts["box"] is not None and not prompts["points"]
          and prompts["box"][0] < prompts["box"][2]
          and prompts["box"][1] < prompts["box"][3], str(prompts))

    ap_mod.get_api_client = lambda: fake_api
    try:
        page6._on_sam_generate()
        app.processEvents()
    finally:
        ap_mod.get_api_client = orig_get_api
    new_polys = [a for a in sample6.annotations
                 if a.type == "poly" and a.producer == "manual"]
    check("SAM 生成多边形写入人工标注",
          len(new_polys) == 1 and len(new_polys[0].coords) == 4
          and c6.sam_prompts()["box"] is None, str(new_polys))

    rect_ann = Annotation.new(label="cat", coords=[100, 100, 300, 240], ann_type="rect")
    page7, sess7, sample7 = make_page(img, [rect_ann])
    page7.set_active_tool("select")
    app.processEvents()
    c7 = page7.canvas
    QTest.mouseClick(c7, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     c7._i2w(QPointF(200, 170)).toPoint())
    app.processEvents()
    check("选择模式可选中待精修标注", c7.selected_annotation() is not None)
    ap_mod.get_api_client = lambda: fake_api
    try:
        page7._on_sam_refine_selected()
        app.processEvents()
    finally:
        ap_mod.get_api_client = orig_get_api
    refined = sample7.annotations[0]
    check("SAM 精修将矩形替换为人工多边形",
          refined.type == "poly" and refined.producer == "manual"
          and len(refined.coords) == 4, str(refined))

    # 人工标注页预处理图预览：可勾选、先刷新流程、保持预览状态
    import base64 as _b64
    _img_b64 = _b64.b64encode(open(img, "rb").read()).decode("ascii")

    class FakePreviewApi:
        def __init__(self):
            self.node_ids = []

        def preview_preprocess_node(self, project_id, node_id="", sample_id=0, include_self=True):
            self.node_ids.append(node_id)
            return {
                "node_id": node_id,
                "sample_id": sample_id,
                "ops": ["preprocess_denoise"],
                "image_base64": _img_b64,
                "width": 640,
                "height": 480,
                "affine": [1, 0, 0, 0, 1, 0],
                "chain_hash": "h",
            }

    page8, sess8, sample8 = make_page(img, [])
    sess8.project_id = 1
    flushed = []
    page8.ws.flush_pipeline = lambda: flushed.append(True)
    page8.ws.has_upstream_preprocess = lambda _nid: True
    page8.set_node("n3", "manual_label", {"name": "人工标注"}, {})
    fake_preview_api = FakePreviewApi()
    ap_mod.get_api_client = lambda: fake_preview_api
    try:
        page8.preview_pre.setChecked(True)
        deadline = time.time() + 3.0
        while time.time() < deadline and not page8._preview_active:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        check("人工标注页预处理图预览异步加载并先保存最新流程",
              page8.preview_pre.isEnabled()
              and page8.preview_pre.isChecked()
              and page8._preview_active
              and bool(flushed)
              and fake_preview_api.node_ids == ["n3"],
              f"checked={page8.preview_pre.isChecked()} active={page8._preview_active} "
              f"flushed={flushed} nodes={fake_preview_api.node_ids}")
    finally:
        ap_mod.get_api_client = orig_get_api

    page8.preview_pre.setChecked(False)
    page8.ws.has_upstream_preprocess = lambda _nid: False
    page8.set_node("n3", "manual_label", {"name": "人工标注"}, {})
    app.processEvents()
    check("预处理工具在标注节点下游时预览勾选禁用",
          not page8.preview_pre.isEnabled()
          and not page8.preview_pre.isChecked()
          and "上游没有预处理" in page8.preview_pre.toolTip(),
          f"enabled={page8.preview_pre.isEnabled()} tip={page8.preview_pre.toolTip()}")

    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
