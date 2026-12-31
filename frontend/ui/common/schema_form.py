"""Schema 驱动参数表单：由节点描述符的 params 自动生成右侧面板控件。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QWidget,
)

from frontend.ui.common.fa_icons import fa_icon

_STYLE = """
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {
  border: 1px solid #D5DDE9; border-radius: 8px; padding: 4px 8px;
  font-size: 12px; background: #FFFFFF; color: #0F172A; min-height: 20px;
}
QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover, QLineEdit:hover {
  border-color: #B6C2D2;
}
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QLineEdit:focus {
  border-color: #2563EB;
}
QPushButton {
  background: #FFFFFF; border: 1px solid #D5DDE9; border-radius: 8px;
}
QPushButton:hover { background: #F8FAFC; border-color: #C3CEDF; }
"""


class SchemaFormWidget(QWidget):
    params_changed = pyqtSignal(dict)

    def __init__(self, schema: Optional[List[Dict[str, Any]]] = None,
                 values: Optional[Dict[str, Any]] = None, parent=None) -> None:
        super().__init__(parent)
        self._schema: List[Dict[str, Any]] = list(schema or [])
        self._values: Dict[str, Any] = dict(values or {})
        self._widgets: Dict[str, QWidget] = {}
        self._labels: Dict[str, QLabel] = {}
        self._loading = False
        self.setStyleSheet(_STYLE)
        self._build()

    def _build(self) -> None:
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.setHorizontalSpacing(8)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if not self._schema:
            tip = QLabel("（该工具无可配置参数）")
            tip.setStyleSheet("font-size: 12px; color: #94A3B8;")
            layout.addRow(tip)
            return
        for spec in self._schema:
            key = spec.get("key")
            if not key:
                continue
            w = self._make_widget(spec)
            if w is None:
                continue
            self._widgets[key] = w
            label = QLabel(str(spec.get("label") or key))
            label.setStyleSheet("font-size: 12px; color: #475569; background: transparent;")
            self._labels[key] = label
            layout.addRow(label, w)
            self._apply_value(key, spec)

    def _make_widget(self, spec: Dict[str, Any]) -> Optional[QWidget]:
        key = spec.get("key", "")
        ptype = spec.get("type", "str")
        if ptype == "int":
            w = QSpinBox()
            w.setRange(int(spec.get("min", -10**9)), int(spec.get("max", 10**9)))
            w.setSingleStep(int(spec.get("step", 1)))
            w.valueChanged.connect(self._emit_changed)
            return w
        if ptype == "float":
            w = QDoubleSpinBox()
            w.setDecimals(int(spec.get("decimals", 3)))
            w.setRange(float(spec.get("min", -1e9)), float(spec.get("max", 1e9)))
            w.setSingleStep(float(spec.get("step", 0.05)))
            w.valueChanged.connect(self._emit_changed)
            return w
        if ptype == "bool":
            w = QCheckBox()
            w.toggled.connect(self._emit_changed)
            return w
        if ptype == "combo":
            w = QComboBox()
            for opt in spec.get("options", []):
                if isinstance(opt, dict):
                    w.addItem(str(opt.get("label", opt.get("value", ""))), opt.get("value"))
                else:
                    w.addItem(str(opt), opt)
            w.currentIndexChanged.connect(self._emit_changed)
            return w
        if ptype == "path":
            container = QWidget()
            h = QHBoxLayout(container)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(4)
            edit = QLineEdit()
            edit.textChanged.connect(self._emit_changed)
            btn = QPushButton()
            btn.setIcon(fa_icon("ellipsis", size=14))
            btn.setToolTip("选择文件夹")
            btn.setFixedSize(30, 30)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)

            def _browse():
                cur = edit.text().strip() or ""
                folder = QFileDialog.getExistingDirectory(container, "选择文件夹", cur)
                if folder:
                    edit.setText(folder)

            btn.clicked.connect(_browse)
            h.addWidget(edit, 1)
            h.addWidget(btn)
            container._edit = edit  # type: ignore[attr-defined]
            return container
        w = QLineEdit()
        w.textChanged.connect(self._emit_changed)
        return w

    def _apply_value(self, key: str, spec: Dict[str, Any]) -> None:
        value = self._values.get(key, spec.get("default"))
        w = self._widgets.get(key)
        if w is None:
            return
        self._loading = True
        try:
            ptype = spec.get("type", "str")
            if ptype == "int":
                w.setValue(int(value or 0))
            elif ptype == "float":
                w.setValue(float(value or 0.0))
            elif ptype == "bool":
                w.setChecked(bool(value))
            elif ptype == "combo":
                idx = w.findData(value)
                if idx < 0:
                    idx = w.findText(str(value))
                if idx >= 0:
                    w.setCurrentIndex(idx)
            elif ptype == "path":
                w._edit.setText(str(value or ""))
            else:
                w.setText(str(value if value is not None else ""))
        finally:
            self._loading = False

    def set_values(self, values: Dict[str, Any]) -> None:
        self._values = dict(values or {})
        for spec in self._schema:
            key = spec.get("key")
            if key in self._widgets:
                self._apply_value(key, spec)

    def set_value(self, key: str, value: Any) -> None:
        """只更新单个字段的显示值（不发射 params_changed）。"""
        spec = next(
            (s for s in self._schema if s.get("key") == key), None
        )
        if spec is None or key not in self._widgets:
            return
        self._values[key] = value
        self._apply_value(key, spec)

    def set_field_visible(self, key: str, visible: bool) -> None:
        widget = self._widgets.get(key)
        if widget is not None:
            widget.setVisible(bool(visible))
        label = self._labels.get(key)
        if label is not None:
            label.setVisible(bool(visible))

    def values(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for spec in self._schema:
            key = spec.get("key")
            w = self._widgets.get(key)
            if w is None:
                continue
            ptype = spec.get("type", "str")
            if ptype == "int":
                result[key] = int(w.value())
            elif ptype == "float":
                result[key] = float(w.value())
            elif ptype == "bool":
                result[key] = bool(w.isChecked())
            elif ptype == "combo":
                data = w.currentData()
                result[key] = data if data is not None else w.currentText()
            elif ptype == "path":
                result[key] = w._edit.text().strip()
            else:
                result[key] = w.text().strip()
        return result

    def _emit_changed(self, *_args) -> None:
        if self._loading:
            return
        values = self.values()
        self._values.update(values)
        self.params_changed.emit(values)
