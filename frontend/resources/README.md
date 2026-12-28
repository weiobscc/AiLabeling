# 前端资源目录

- `icons/`：界面图标（来自 [Lucide Icons](https://github.com/lucide-icons/lucide)，ISC License，见 `icons/LICENSE`）。
- `icons/ui/`：用于 QSS 的内联小图标（勾选、下拉/树形箭头），由同名 SVG 导出 1x/2x PNG（`*.png` / `*@2x.png`）保证 QSS 跨平台稳定渲染。
- `logo.svg`：软件标志。

图标通过 `frontend/ui/common/fa_icons.py` 的 `icon()/fa_icon()` 统一按需着色渲染，
离线可用，不依赖外部路径。
