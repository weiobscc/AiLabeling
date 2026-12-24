# AiLabeling 架构文档

> 更新时间：2026-12-24

## 1. 项目概述

AiLabeling 是一个**前后端分离**的通用图片标注、预处理与训练数据准备工具，覆盖 YOLO 检测/实例分割与 PaddleOCR 标注，可导出标准 YOLO / COCO / PaddleOCR 数据集。

- **后端**：FastAPI REST API + SQLAlchemy + SQLite（`backend/data/ailabeling.db`）
- **前端**：PyQt6 桌面客户端
- **通信**：HTTP（httpx，`trust_env=False`），默认地址 `http://127.0.0.1:8100`
- **依赖环境**：`envmanger/` 按环境隔离 `site-packages/`，Python 3.14 直接运行，无需 `.venv`

---

## 2. 目录结构

```
AiLabeling/
│
├── backend/                              # FastAPI 后端
│   ├── main.py                           # 入口：创建 app、路由、JobWorker 生命周期、argparse 启动
│   ├── database.py                       # SQLAlchemy 引擎 + SessionLocal + 轻量迁移
│   ├── models.py                         # ORM 模型（6 张表）
│   ├── schemas.py                        # Pydantic 请求/响应模型
│   ├── tools_registry.py                 # ★ 节点/工具定义 —— 单一数据源
│   ├── routers/
│   │   ├── projects.py                   # 项目 CRUD、标签管理、pipeline 保存
│   │   ├── samples.py                    # 样本扫描/列表/更新/删除、标注增删与批量同步
│   │   ├── preprocess.py                 # 传统预处理执行
│   │   ├── detection.py                  # YOLO / PaddleOCR 推理（当前 Mock 引擎）
│   │   ├── export.py                     # 数据集导出路由、PaddleOCR 导出、数据集扫描
│   │   ├── jobs.py                       # 训练池任务列表/创建/取消
│   │   └── tools.py                      # 工具注册表 API
│   ├── services/
│   │   ├── project_service.py            # 项目目录骨架与根目录解析
│   │   ├── pipeline_service.py           # pipeline_json 校验与默认参数补齐
│   │   ├── preprocess_service.py         # 预处理操作、派生图、仿射变换链
│   │   ├── dataset_export.py             # ★ YOLO/COCO 导出、划分、预处理坐标映射
│   │   └── job_service.py                # 单 worker 训练队列
│   └── data/
│       └── ailabeling.db                 # 本地 SQLite 运行数据
│
├── frontend/                             # PyQt6 前端
│   ├── main.py                           # 入口：QApplication + MainWindow
│   ├── api_client.py                     # ★ httpx HTTP 客户端
│   ├── schema.py                         # dataclass（Sample, Annotation）
│   ├── session.py                        # ★ RuntimeSession（样本/标注缓存 + API 代理）
│   ├── project_manager.py                # 项目 CRUD 代理
│   ├── tools_registry.py                 # 工具缓存与离线 fallback
│   ├── core/
│   │   ├── store.py                      # 轻量响应式 Store
│   │   └── sync.py                       # SyncQueue 防抖同步队列
│   └── ui/
│       ├── main/
│       │   ├── main_window.py            # ★ 主窗口：项目切换、流程面板、同步队列
│       │   ├── project_menu.py           # 项目管理菜单
│       │   └── project_dialog.py         # 启动项目选择/创建对话框
│       ├── parts/
│       │   └── flow_workspace.py         # ★ 工作区：节点路由、切图、流程执行
│       ├── common/
│       │   ├── tool_panel.py             # 工具选择面板
│       │   ├── tool_flow_view.py         # 流程节点视图（实例级节点）
│       │   ├── tool_base_window.py       # 依赖说明页
│       │   ├── schema_form.py            # schema 驱动参数表单
│       │   └── fa_icons.py               # Font Awesome 7 本地 SVG 图标加载
│       └── tools/
│           ├── image_canvas.py           # 自绘画布：缩放/平移/矩形/四点框/多边形/画笔/橡皮擦
│           ├── sample_strip.py           # 分页懒加载缩略图条（共享缓存）
│           ├── view_common.py            # overlay 构建、颜色、摘要
│           ├── workbench.py              # ★ 标注工作台基类（公共工具栏 + 右侧停靠面板）
│           ├── annotate_page.py          # 矩形/多边形/画笔标注页
│           ├── ocr_annotate_page.py      # OCR 四点框 + 文本标注页
│           ├── detect_page.py            # 推理页（含手工修补标注）
│           ├── preprocess_page.py        # 预处理参数与派生图预览
│           ├── export_page.py            # 数据集导出页
│           └── train_page.py             # 训练池页面
│
├── envmanger/                            # 依赖环境管理
│   ├── envmanger.py                      # 解析/检查/安装/激活环境
│   ├── common/                           # 后端公共依赖
│   ├── ui/                               # PyQt6 界面依赖
│   ├── cuda/                             # GPU 依赖（按需安装）
│   └── others/                           # yolo / paddleocr 专属依赖
│
├── tests/
│   ├── test_e2e.py                       # 端到端 API 测试（68 条）
│   └── test_new_features.py              # 新功能测试（56 条）
│
├── docs/
│   ├── architecture.md                   # 本文档
│   └── 后续修改计划.md
│
└── project/                              # 默认项目工作区（项目目录：images/derived/annotations/datasets/runs/models）
```

---

## 3. 数据库设计

### 3.1 表关系

```
projects ──1:n── tools            流程工具（旧版兼容）
projects ──1:n── labels           项目标签
projects ──1:n── samples          样本图片（width/height/status/meta_json）
projects ──1:n── jobs             训练池任务
samples  ──1:n── annotations      标注（rect/poly/ocr_quad 等）
```

### 3.2 关键字段

| 表.字段 | 说明 |
|---------|------|
| `projects.root_dir` | 项目工作目录（images/derived/datasets/runs/models） |
| `projects.task_type` | 项目任务类型（默认 `yolo_detect`） |
| `projects.pipeline_json` | 实例级流程图：`{schema_version, nodes:[{id,tool_id,params,level,order}]}` |
| `projects.labels` | 标签关系表，持久化类别 |
| `samples.width/height` | 按需读取并缓存；未读取前可为 0，后端导出/推理会懒加载 |
| `samples.meta_json` | 扩展元数据（如预处理派生图路径） |
| `annotations.type` | `rect` / `poly` / `ocr_quad` 等 |
| `annotations.coords_json` | 坐标：矩形 `[x1,y1,x2,y2]`；多边形/四点框 `[[x,y],...]` |
| `annotations.text` | OCR 文本 |
| `annotations.producer` | `manual` 或 `auto:<tool_id>...` |
| `annotations.locked` | AI 标注默认锁定，避免人工误删 |
| `jobs.*` | `job_type/dataset_path/params_json/status/progress/message/output_dir` |

---

## 4. 核心设计原则

| 原则 | 实现 |
|------|------|
| **单一数据源** | 节点/工具、参数 schema、依赖环境均在 `backend/tools_registry.py`；前端启动同步，离线使用 fallback |
| **数据驱动界面** | pipeline 节点参数驱动右侧面板/流程节点；schema_form 按注册表生成表单 |
| **前后端分离** | 所有读写经 HTTP API；前端 `RuntimeSession` 做轻量缓存 |
| **自动同步** | 流程参数改动经 `SyncQueue` 300ms 防抖写回；标注增删单次请求完成（后端同时更新样本状态） |
| **懒加载** | 样本列表轻量加载元数据；缩略图按可视宽度分页加载并按目标尺寸解码；图片尺寸按需读取 |
| **缓存优先** | 画布缓存最近图片（同路径刷新不重解码）；所有样本条共享缩略图 LRU 缓存 |
| **坐标系约定** | 标注统一存原图坐标；导出预处理图时由预处理链仿射变换映射到结果图坐标 |
| **环境隔离** | 各环境独立 `site-packages`，通过 `envmanger` 注入 `sys.path` |

---

## 5. API 路由表

### 5.1 健康检查 / 工具注册表

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查 |
| GET | `/api/tools/groups` | 工具分组 |
| GET | `/api/tools/registry` | 完整工具注册表 |
| GET | `/api/tools/{tool_id}` | 单个工具定义 |

### 5.2 项目 / 流程 / 标签

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/projects` | 项目列表 |
| POST | `/api/projects` | 创建项目（支持自定义 `root_dir` 并创建目录骨架） |
| GET/PUT/DELETE | `/api/projects/{id}` | 项目详情/更新/删除 |
| GET/PUT | `/api/projects/{id}/pipeline` | 读取/保存规范化流程 |
| GET/POST | `/api/projects/{id}/labels` | 标签列表/新增 |
| DELETE | `/api/projects/{id}/labels/{name}?purge=true` | 删除标签并可选清理关联标注 |

### 5.3 样本 / 标注

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/projects/{id}/samples` | 样本列表（含标注） |
| POST | `/api/projects/{id}/samples/scan` | 扫描文件夹入库 |
| POST | `/api/projects/{id}/samples/batch` | 批量添加样本 |
| GET/PUT/DELETE | `/api/samples/{id}` | 单个样本读写/删除 |
| GET/POST | `/api/samples/{id}/annotations` | 标注列表/创建（后端同步刷新样本状态） |
| POST | `/api/samples/{id}/annotations/batch` | 标注增量同步（upsert/delete） |
| DELETE | `/api/annotations/{ann_id}` | 删除标注 |
| DELETE | `/api/samples/{id}/annotations/clear` | 清空样本标注（按 producer） |

### 5.4 预处理 / 推理

| 方法 | 路由 | 说明 |
|------|------|------|
| POST | `/api/preprocess/run` | 单节点预处理，生成派生图并返回变换参数 |
| POST | `/api/detection/run` | YOLO / PaddleOCR 推理（当前 Mock） |

### 5.5 导出 / 数据集

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/export/preview/{project_id}` | 导出统计预览（支持 `format`、`include_auto`） |
| POST | `/api/export/dataset` | 导出 YOLO/COCO 数据集（`/api/export/yolo` 兼容别名） |
| POST | `/api/export/paddleocr` | 导出 PaddleOCR det/rec 数据集 |
| GET | `/api/export/datasets/{project_id}` | 扫描项目 datasets 下的数据集与 manifest |

`/api/export/dataset` 请求字段：`project_id, output_dir, format(yolo_det|yolo_seg|coco_det|coco_seg), image_source(original|preprocessed), include_auto, copy_images, val_ratio, test_ratio, seed`。

### 5.6 训练池

| 方法 | 路由 | 说明 |
|------|------|------|
| GET/POST | `/api/projects/{id}/jobs` | 任务列表/创建训练任务 |
| POST | `/api/jobs/{job_id}/cancel` | 取消任务 |

---

## 6. 数据集导出设计

### 6.1 输出目录约定

输出根目录后自动追加一级格式文件夹：

```
输出根目录/
├── yolo_det/     # YOLO 检测
├── yolo_seg/     # YOLO 实例分割
├── coco_det/     # COCO 检测
├── coco_seg/     # COCO 实例分割
├── paddleocr_det/
└── paddleocr_rec/
```

默认输出根目录为 `项目目录/datasets/`。

### 6.2 YOLO 结构

```
yolo_det|yolo_seg/
├── images/{train,val,test}/
├── labels/{train,val,test}/     # det: class cx cy w h；seg: class x1 y1 x2 y2 ...
├── data.yaml                    # train: images/train, val: images/val, test 可选
├── classes.txt
└── manifest.json                # 格式、图片源、划分、类别、预处理链
```

### 6.3 COCO 结构

```
coco_det|coco_seg/
├── images/{train,val,test}/
├── annotations/
│   ├── instances_train.json
│   ├── instances_val.json
│   └── instances_test.json      # 有测试集时生成
└── manifest.json
```

- `file_name` 为相对 `images/` 的 `split/文件名`；
- `coco_seg` 输出 `bbox`、`segmentation`、`area`、`iscrowd` 等标准字段。

### 6.4 划分与预处理图

- 按 `seed + 样本路径` 哈希稳定排序后切分，重复导出结果一致；
- `manifest.json` 记录 `splits.counts`、`splits.files`、`val_ratio/test_ratio/seed`；
- `image_source=preprocessed` 时按流程顺序提取预处理节点，对原图执行链式处理并生成结果图，同时把标注坐标经组合仿射变换映射到结果图坐标系。当前支持 `resize / rotate / gray / denoise / brightness` 的组合。

---

## 7. 前端界面架构

### 7.1 主窗口布局

- 左侧 `QDockWidget`：项目切换、`▶ 执行`、`＋ 添加工具`、流程节点视图；
- 右侧 `FlowWorkspace`：按节点 `kind/page` 路由到对应工具页；
- 底部状态栏：流程/标注操作消息、同步状态。

### 7.2 标注工作台（`AnnotationWorkbench`）

- **公共工具面板**：悬浮在画布顶部、背景透明，使用 Font Awesome 7 轮廓图标（本地 SVG 渲染，支持正常/悬停/选中/禁用配色），可折叠/展开；
- **公共工具集**：`select / rect / quad / polygon / brush / eraser`，各页面通过 `enabled_tool_ids` 声明启用项，未启用项灰色禁用；
- **画布工具**：拖拽矩形、四点 OCR 框、逐点多边形（双击/点击起点/Enter 完成）、手绘多边形画笔、点击/双击/Delete 删除、橡皮擦；
- **右侧停靠面板**：`标签管理` 公共 Tab（非标注工具可隐藏）+ 各工具专属 Tab；整体可收起/展开，宽度按布局挤压画布；
- **画布行为**：面板折叠/展开、窗口缩放时图片保持居中；自动适应状态重新适配，手动缩放状态保持倍率居中；同路径刷新不重解码并保留缩放。

### 7.3 图片切换与绘制性能

- 切图仅刷新当前可见页面，不刷新隐藏页面；
- 同页切图只更新缩略图高亮/文字，不重建列表；
- 样本缩略图共享 LRU 缓存，使用 `QImageReader` 按目标尺寸解码；
- 标签用量一次遍历统计，类别下拉仅在标签集合变化时刷新；
- 绘制/删除标注只发一次创建/删除请求，前端只做单次页面刷新。

---

## 8. 工具注册表

节点描述符字段：`id/name/group/category/kind/page/env/description/dependencies/params/produces/consumes`。

| kind | 说明 | 典型工具 |
|------|------|---------|
| `source` | 数据源 | image_loader |
| `preprocess` | 传统预处理 | preprocess_resize/rotate/gray/denoise/brightness |
| `annotate` | 人工标注 | rect_label, polygon_label, ocr_label |
| `infer` | AI 推理 | yolo_detect, yolo_segment, paddleocr_detect |
| `export` | 数据集导出 | export_yolo, export_paddleocr |
| `train` | 训练 | train_yolo, train_paddleocr |

---

## 9. 启动与运行

### 9.1 依赖安装（envmanger）

```powershell
cd d:\Projects\AiLabeling
python -m envmanger list
python -m envmanger check common ui
python -m envmanger install common ui
python -m envmanger install others/yolo
```

每个环境独立 `site-packages/`，由 `envmanger` 注入 `sys.path`；缺失依赖默认自动安装（`ENVMANGER_AUTO_INSTALL=0` 可关闭）。

### 9.2 启动后端

```powershell
python -m backend.main --host 127.0.0.1 --port 8100 --reload
```

### 9.3 启动前端

```powershell
python -m frontend.main
```

### 9.4 运行测试

```powershell
python tests\test_e2e.py
python tests\test_new_features.py
```

---

## 10. 完整使用流程

```
步骤1: 启动后端与前端
步骤2: 选择/新建项目（项目目录含 images/derived/annotations/datasets/runs/models）
步骤3: 左侧搭建流程：加载图片 → 预处理 → 标注 → 推理 → 导出 → 训练
步骤4: 在标注页标注矩形/多边形/画笔/OCR 四点框，右侧管理标签与类别
步骤5: 可选：执行预处理生成派生图预览；执行 Mock 推理生成 AI 预标注
步骤6: 打开导出节点，选择格式（YOLO/COCO、检测/分割）、图片来源（原图/预处理后）、
        val/test 比例与 seed → 生成数据集到 输出目录/<格式>/ 
步骤7: 训练页选择数据集加入训练池，后端 JobWorker 顺序执行
```
