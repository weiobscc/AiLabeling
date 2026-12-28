"""P1 画布能力测试（离屏）：OBB / 关键点 / 分类 / 多边形插点删点吸附 / 复制。

运行方式（项目根目录）：
    python tests\\test_p1_canvas.py
"""
from __future__ import annotations

import os
import sys
import tempfile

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

    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
