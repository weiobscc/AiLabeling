# AiLabeling 架构文档

> 更新时间：2026-12-31

## 1. 项目概述

AiLabeling 是一个**前后端分离**的通用图片标注、预处理与训练数据准备工具，覆盖 YOLO 检测/实例分割与 PaddleOCR 标注，可导出标准 YOLO / COCO / PaddleOCR 数据集。流程为**单流程有向图**：同一份共享样本池通过节点级 `annotation_set_id` 隔离不同标注工具的标注，节点间用显式 `links` 表达数据流并通过输入/输出端口类型校验链路；导出节点可汇聚多个上游标注工具（分开或合并导出）。

- **后端**：FastAPI REST API + SQLAlchemy + SQLite（`backend/data/ailabeling.db`，启动时自动创建/迁移，不纳入 Git）
- **前端**：PyQt6 桌面客户端
- **通信**：HTTP（httpx，`trust_env=False`），默认地址 `http://127.0.0.1:8100`
- **依赖环境**：`envmanger/` 按环境隔离 `site-packages/`，Python 3.14 直接运行，无需 `.venv`；工具环境通过 `# envmanger: shared-runtime` 复用 `cuda` 共享环境（自动检测 NVIDIA 显卡：有卡装 GPU 版 PyTorch 2.7+ / CUDA 12.8，支持 RTX 50 系列/Blackwell，无卡装 CPU 版），不重复安装 torch/torchvision

---

## 2. 目录结构

```
AiLabeling/
│
├── backend/                              # FastAPI 后端
│   ├── main.py                           # 入口：创建 app、路由、JobWorker 生命周期、argparse 启动
│   ├── database.py                       # SQLAlchemy 引擎 + SessionLocal + 字段/索引轻量迁移
│   ├── models.py                         # ORM 模型（7 张表，含 annotation_sets）与 ann_id 生成
│   ├── schemas.py                        # Pydantic 请求/响应模型
│   ├── tools_registry.py                 # ★ 节点/工具定义 —— 单一数据源
│   ├── routers/
│   │   ├── projects.py                   # 项目 CRUD、标签与统计、pipeline、标注集管理、项目目录删除、模板创建
│   │   ├── samples.py                    # 轻量样本索引/批量详情、标注增删与幂等批量同步
│   │   ├── preprocess.py                 # 传统预处理执行
│   │   ├── detection.py                  # 统一模型推理（model_infer，Mock 按任务输出对应类型）
│   │   ├── sam.py                        # SAM 交互式辅助分割（模型目录 + 点/框提示生成多边形）
│   │   ├── models.py                     # 统一模型下载中心（魔搭 / HuggingFace / 镜像 / 直链）
│   │   ├── export.py                     # 数据集导出路由、PaddleOCR 导出、数据集扫描
│   │   ├── merge.py                      # 数据集合并路由（同步合并 + 后台合并任务/取消/列表）
│   │   ├── imports.py                    # 标准格式数据集导入（VOC/YOLO/COCO/PaddleOCR）
│   │   ├── jobs.py                       # 训练池任务列表/创建/取消
│   │   └── tools.py                      # 工具注册表与模板 API
│   ├── services/
│   │   ├── project_service.py            # 项目目录骨架、根目录解析与安全目录删除
│   │   ├── project_snapshot.py           # ★ 项目目录便携快照（project.json/标注侧车/图片副本）自动同步与项目导入（文件夹/zip）
│   │   ├── pipeline_service.py           # pipeline_json v3 校验、默认参数/标注集补齐、上游来源解析
│   │   ├── templates.py                  # ★ 项目与流程模板（空白/YOLO/OCR）
│   │   ├── preprocess_service.py         # 预处理操作、派生图、仿射变换链、链哈希缓存与坐标逆映射
│   │   ├── dataset_export.py             # ★ YOLO/COCO 导出、划分、预处理坐标映射、校验报告
│   │   ├── dataset_merge.py              # ★ 同类型多数据集合并（YOLO/COCO/PaddleOCR，类别并集/严格、重名/划分策略）
│   │   ├── dataset_import.py             # ★ 标准标注格式导入、标签映射、去重
│   │   ├── model_store.py                # ★ 统一模型仓库 backend/model_zoo/ 目录管理
│   │   ├── model_hub.py                  # ★ 模型下载中心（魔搭/HuggingFace/镜像/直链，进度/取消）
│   │   ├── sam_service.py                # SAM 2.1 交互式辅助分割（真实模型适配，缺失/失败回退 Mock，模型目录 sam/）
│   │   ├── inference_service.py          # ★ 推理服务（请求规范化、图像源/坐标映射、标注入库；委托引擎层）
│   │   ├── inference_engines.py          # ★ 推理引擎层：Mock / YOLO(ultralytics) / PaddleOCR（惰性导入、可用性探测、EngineUnavailable）
│   │   └── job_service.py                # 单 worker 任务队列（训练 + 推理/导出/预处理/合并任务，进度/日志/协作式取消）
│   ├── model_zoo/                        # 统一模型权重目录（.gitignore 忽略权重文件）
│   │   ├── sam/                          # SAM 2.1 权重（Tiny / Small / Base+ / Large）
│   │   ├── yolo/                         # YOLO 预训练权重
│   │   └── paddleocr/                    # PaddleOCR 权重
│   └── data/
│       └── ailabeling.db                 # 本地 SQLite 运行数据（.gitignore，启动自动创建/迁移）
│
├── frontend/                             # PyQt6 前端
│   ├── main.py                           # 入口：QApplication + MainWindow
│   ├── api_client.py                     # ★ httpx HTTP 客户端
│   ├── schema.py                         # dataclass（Sample, Annotation）
│   ├── session.py                        # ★ RuntimeSession（轻量索引 + 详情 LRU + 撤销/同步）
│   ├── project_manager.py                # 项目 CRUD 代理
│   ├── tools_registry.py                 # 工具缓存与离线 fallback
│   ├── core/
│   │   ├── store.py                      # 轻量响应式 Store
│   │   ├── sync.py                       # SyncQueue + AnnotationSyncQueue 防抖同步队列
│   │   ├── undo.py                       # 按样本快照撤销/重做栈
│   │   └── flow_plan.py                  # 流程串行执行计划（排序/执行模式选择/下游节点计算）
│   └── ui/
│       ├── main/
│       │   ├── main_window.py            # ★ 主窗口：项目切换、流程面板、同步队列
│       │   └── startup_page.py           # 主窗口内嵌启动首页（软件信息 + 项目列表 + 环境准备 + 新建项目模板对话框）
│       ├── parts/
│       │   └── flow_workspace.py         # ★ 工作区：节点路由、切图、流程执行
│       ├── common/
│       │   ├── tool_panel.py             # 工具选择面板（搜索、最近使用 QSettings 持久化、系统工具隐藏/置灰）
│       │   ├── tool_flow_view.py         # 流程节点视图（实例级节点）
│       │   ├── tool_base_window.py       # 依赖说明页
│       │   ├── schema_form.py            # schema 驱动参数表单
│       │   ├── model_download_dialog.py  # 模型下载中心（魔搭/HuggingFace/镜像/直链，进度/取消/删除）
│       │   └── fa_icons.py               # Font Awesome 7 本地 SVG 图标加载
│       └── tools/
│           ├── image_canvas.py           # 自绘画布：缩放/平移/矩形/四点框/多边形/画笔/橡皮擦
│           ├── sample_strip.py           # 分页懒加载缩略图条（共享缓存、状态/标签组合筛选、加载/失败占位与重试）
│           ├── view_common.py            # overlay 构建、颜色、摘要
│           ├── workbench.py              # ★ 标注工作台基类（公共工具栏 + 右侧停靠面板）
│           ├── annotate_page.py          # 统一人工标注页（画布工具条切换各类标注）
│           ├── ocr_annotate_page.py      # OCR 四点框 + 文本标注页
│           ├── detect_page.py            # 统一模型推理页（任务/模型/引擎下拉，模型可输入本地权重；非阻塞后台任务、进度/失败统计/停止、实际引擎与回退提示）
│           ├── preprocess_page.py        # 预处理参数与派生图预览（节点预处理链预览、整批链任务进度/取消）
│           ├── export_page.py            # 数据集导出页（异步预览统计、上游来源选择、后台导出任务、进度/停止/日志与产物树、合并上游来源勾选）
│           ├── merge_page.py             # 数据集合并页（多目录列表、合并策略、后台任务进度/停止/结果日志）
│           └── train_page.py             # 训练池页面（Mock 开关、状态/进度、取消反馈、任务日志面板）
│
├── envmanger/                            # 依赖环境管理
│   ├── envmanger.py                      # 解析/检查/安装/激活环境（含共享 torch 运行时机制）
│   ├── common/                           # 后端公共依赖
│   ├── ui/                               # PyQt6 界面依赖
│   ├── cuda/                             # 共享 Torch 运行时（检测 N 卡装 CUDA 12.8 GPU 版，支持 RTX 50 系列，否则 CPU 版；工具环境复用）
│   └── others/                           # yolo（shared-runtime）/ paddleocr / models（模型下载环境）
│
├── tests/
│   ├── test_e2e.py                       # 端到端 API 测试（101 条）
│   ├── test_new_features.py              # 新功能测试（61 条）
│   ├── test_p0_features.py               # P0 轻量索引/批量同步/生命周期测试（34 条）
│   ├── test_p0_frontend.py               # P0 前端会话/撤销/同步回滚/编辑/AI 微调测试（49 条）
│   ├── test_p1_import.py                 # P1 标准格式导入与格式转换测试（25 条）
│   ├── test_p1_complete.py               # P1 OBB/Pose/Cls、校验报告、OCR 透视裁剪与配置测试（41 条）
│   ├── test_p1_canvas.py                 # P1 画布 OBB/关键点/分类/多边形编辑/复制/AI 微调/SAM 辅助/标签选择链路与预处理预览可用性测试（28 条）
│   ├── test_p1_annotation_sets.py        # 单流程 + 标注集隔离/端口类型校验/链哈希预处理缓存/导出上游来源分别与合并/前端活动标注集测试（35 条）
│   ├── test_p1_project_import.py         # 项目便携快照自动维护/zip 与文件夹导入/标注集重映射/导入后继续标注/主页导入按钮测试（35 条）
│   ├── test_p1_tasks.py                  # 训练池任务闭环：Mock 长任务/进度日志/运行中取消/训练页日志面板与统一训练工具测试（22 条）
│   ├── test_p1_infer_tasks.py            # 8.2 推理页非阻塞：后台推理任务/进度失败统计/取消/推理页交互测试（25 条）
│   ├── test_p1_flow_status.py            # 流程节点状态/串行执行/单节点与执行到当前/失败定位/过期/统一工具/节点关系连线/链路类型保护与刷新界面测试（34 条）
│   ├── test_p1_export_tasks.py           # 8.4 预览 image_source/后台导出与预处理任务/取消/统一导出页与预处理页异步预览与防抖测试（41 条）
│   ├── test_p1_sample_tool_ux.py         # 8.5 样本条状态筛选/缩略图占位重试/工具面板最近使用与系统工具规则测试（29 条）
│   ├── test_p2_engines.py                # P2-8 推理引擎：状态接口/Mock与auto回退/显式提示/YOLO/PaddleOCR/SAM适配与推理页测试（39 条）
│   ├── test_p4_prepare.py                # P4 envmanger 报告、共享 torch 机制、模板 API、首页环境面板与模型下载对话框测试（34 条）
│   └── test_p1_merge.py                  # 数据集合并工具：多格式合并/策略校验/后台任务/合并页/流程衔接测试（23 条）
│
├── start.py / start.bat / start.sh       # 统一启动脚本（检查/安装环境 + 启动后端与桌面前端）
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
projects ──1:n── annotation_sets  节点级标注集元数据（轻量隔离单位）
projects ──1:n── samples          样本图片（width/height/status/meta_json）
projects ──1:n── jobs             训练池任务
samples  ──1:n── annotations      标注（rect/poly/ocr_quad 等，按 annotation_set_id 隔离）
```

### 3.2 关键字段

| 表.字段 | 说明 |
|---------|------|
| `projects.root_dir` | 项目工作目录（images/derived/datasets/runs/models） |
| `projects.task_type` | 项目任务类型（默认 `yolo_detect`） |
| `projects.pipeline_json` | 实例级单流程有向图：`{schema_version:3, nodes:[{id,tool_id,params,level,order}], links:[{from,to}]}`；标注产出节点（`manual_label/ocr_label/model_infer`）在 `params.annotation_set_id` 绑定独立标注集，规范化时缺省自动生成 `set_<12hex>`；`links` 经输入/输出端口类型校验（`ports_compatible`），非法连线保存时报错 |
| `projects.labels` | 标签关系表，持久化项目共享标签池 |
| `samples.width/height` | 按需读取并缓存；未读取前可为 0，后端导出/推理会懒加载 |
| `samples.meta_json` | 扩展元数据；`derived[chain_hash]` 记录预处理链缓存信息（路径、宽高、仿射、步骤、chain_hash） |
| `annotations.type` | `rect` / `poly` / `ocr_quad` / `obb` / `keypoint` / `cls` 等 |
| `annotations.coords_json` | 坐标：矩形 `[x1,y1,x2,y2]`；多边形/四点框/OBB `[[x,y],...]`；关键点 `[[x,y],...]`；分类 `[]` |
| `annotations.label` | 类别标签；OCR 标注固定为 `text`（类型标记，不进入项目标签库） |
| `annotations.text` | OCR 识别文本；对文本标注而言文本即标注内容 |
| `annotations.meta_json` | 关键点 `bbox/visibility`、OCR `difficult` 等扩展字段 |
| `annotations.producer` | `manual` 或 `auto:<tool_id>...` |
| `annotations.locked` | AI 标注默认锁定，避免人工误删 |
| `annotations.annotation_set_id / source_node_id` | 标注所属标注集（必填隔离单位，默认 `default`）；`source_node_id` 仅作来源节点溯源，可选 |
| `jobs.*` | `job_type/dataset_path/params_json/status/progress/message/log_json/result_json/output_dir`；训练任务 `train_yolo/train_paddleocr`（由统一工具 `model_train` 按 framework 映射），推理 `infer`，导出 `export_dataset/export_paddleocr`（由统一工具 `export_dataset` 按 format 路由），预处理 `preprocess`，数据集合并 `merge_dataset`；状态约定 `pending/running/success/failed/cancelled` |

### 3.3 索引与迁移

| 索引 | 作用 |
|------|------|
| `samples.project_id`（`ix_samples_project_id`） | 项目样本列表/过滤/分页 |
| `annotations.sample_id`（`ix_annotations_sample_id`） | 标注计数与样本详情加载 |
| `annotations.ann_id`（`ix_annotations_ann_id`，UNIQUE） | 幂等批量同步与按 ann_id 删除 |
| `annotations.annotation_set_id` / `(sample_id, annotation_set_id)` | 标注集隔离、按标注集计数/状态计算与同步 |

- 启动时 `init_db()` 依次执行 `create_all → _migrate_columns → _migrate_indexes`：旧库自动补齐缺失字段与索引；若旧库存在重复 `ann_id`，先去重再建立唯一索引。
- `backend/data/*.db` 及其 journal/wal/shm 文件均为本地运行数据，已加入 `.gitignore` 并不纳入 Git；首次启动会自动创建，删除后重启即初始化空库。

---

## 4. 核心设计原则

| 原则 | 实现 |
|------|------|
| **单一数据源** | 节点/工具、参数 schema、依赖环境均在 `backend/tools_registry.py`；前端启动同步，离线使用 fallback |
| **数据驱动界面** | pipeline 节点参数驱动右侧面板/流程节点；schema_form 按注册表生成表单 |
| **前后端分离** | 所有读写经 HTTP API；前端 `RuntimeSession` 做轻量缓存 |
| **自动同步** | 流程参数改动经 `SyncQueue` 300ms 防抖写回；标注编辑本地优先，经 `AnnotationSyncQueue` 280ms 防抖合并为 batch upsert/delete，携带幂等 `ann_id` |
| **撤销/重做** | 按样本保存快照栈，`Ctrl+Z` 撤销、`Ctrl+Y / Ctrl+Shift+Z` 重做；撤销/重做同样生成增量同步；同步失败回滚到后端状态并提示 |
| **懒加载** | 样本列表仅返回轻量索引（`id/path/name/width/height/status/annotation_count`），标注详情按当前样本/当前页批量加载并做 LRU 缓存；缩略图分页懒加载并按目标尺寸解码 |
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
| GET | `/api/tools/templates` | 项目/流程模板列表（空白、检测、分割、OBB、姿态、分类、OCR） |
| GET | `/api/tools/{tool_id}` | 单个工具定义 |

### 5.2 项目 / 流程 / 标签

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/projects` | 项目列表 |
| POST | `/api/projects` | 创建项目（支持自定义 `root_dir` 并创建目录骨架；可传 `template` 带出任务类型、标签与流程节点） |
| POST | `/api/projects/import` | 导入项目文件夹或 `.zip` 压缩包（读取 `project.json` 快照与 `annotations/sample_*.json` 侧车，重建项目/流程/标签/标注集/样本/标注并重映射图片与冲突标注集 ID） |
| GET/PUT/DELETE | `/api/projects/{id}` | 项目详情/更新/删除；DELETE 支持 `delete_files=false`（默认，保留本地目录）/`true`（经安全校验后删除 `root_dir`） |
| GET/PUT | `/api/projects/{id}/pipeline` | 读取/保存规范化流程（v3：`nodes` + `links`，校验端口兼容并补齐标注集 ID） |
| GET/POST | `/api/projects/{id}/annotation-sets` | 标注集列表/新建（`id/name/labels`；流程规范化和标注写入时也会自动补建） |
| PUT/DELETE | `/api/projects/{id}/annotation-sets/{set_id}` | 更新标注集名称/标签体系；删除标注集并清理其标注 |
| GET/POST | `/api/projects/{id}/labels` | 标签列表/新增（项目共享标签池） |
| GET | `/api/projects/{id}/label-stats` | 各标签标注数量统计（支持 `annotation_set_id` 按标注集统计） |
| DELETE | `/api/projects/{id}/labels/{name}?purge=true` | 删除标签并可选清理关联标注（可按 `annotation_set_id` 限定） |
| DELETE | `/api/projects/{id}/annotations/clear?producer=&annotation_set_id=` | 按 producer 前缀/标注集清理项目级 AI 标注 |

### 5.3 样本 / 标注

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/projects/{id}/samples` | 轻量样本列表（不含标注正文），支持 `offset/limit/status/label/annotation_set_id`（默认 `default`，`*` 全部） |
| POST | `/api/projects/{id}/samples/scan` | 扫描文件夹入库（返回轻量列表） |
| POST | `/api/projects/{id}/samples/batch` | 批量添加样本（返回轻量列表） |
| POST | `/api/samples/details` | 按样本 ID 批量获取详情（按 `annotation_set_id` 返回标注集标注），供当前页详情缓存 |
| GET/PUT/DELETE | `/api/samples/{id}` | 单个样本详情读写/删除（GET 支持 `annotation_set_id`） |
| GET/POST | `/api/samples/{id}/annotations` | 标注列表（支持 `producer/annotation_set_id/offset/limit`）/创建（携带 `annotation_set_id`，后端同步刷新样本状态） |
| POST | `/api/samples/{id}/annotations/batch` | 幂等增量同步：按 `ann_id` 在 `annotation_set_id` 作用域内 upsert/delete，返回该标注集最新标注 |
| DELETE | `/api/annotations/{ann_id}` | 删除标注 |
| DELETE | `/api/samples/{id}/annotations/clear` | 清空样本标注（按 `producer/annotation_set_id`） |

### 5.4 预处理 / 推理

| 方法 | 路由 | 说明 |
|------|------|------|
| POST | `/api/preprocess/run` | 单节点预处理，生成派生图并返回变换参数（支持 `node_id` 上游链） |
| POST | `/api/preprocess/preview` | 在内存中计算单张样本的节点预处理链预览并返回 base64 PNG（不落盘、不写样本元数据），用于原图/预览切换与标注页只读预览 |
| POST | `/api/preprocess/node` | 按节点上游完整预处理链生成/复用派生图（同步单张/整批）：按 `(sample_id, chain_hash)` 缓存到 `derived/chains/<chain_hash>/`，返回 `affine/steps/cached/chain_hash` |
| POST | `/api/preprocess/tasks` | 创建后台预处理链任务（整批派生图，进度/日志/取消，结果含 `processed/total/cached/generated/chain_hash/ops`） |
| GET/POST | `/api/preprocess/tasks/{job_id}` / `cancel` | 查询/取消预处理任务；`GET /api/preprocess/projects/{id}/preprocess-tasks` 列表 |
| GET | `/api/detection/engines` | 推理引擎可用性状态（Mock/YOLO/PaddleOCR 的 `available` 与安装/权重提示，未安装不阻塞启动） |
| POST | `/api/detection/run` | 同步推理（保留兼容）：`project_id/tool_id/node_id/task/model/conf/iou/annotation_set_id/image_source/engine`；`engine=mock` 强制 Mock，`auto` 真实引擎优先、缺失回退 Mock 并返回 `fallback_reason`，显式 `yolo/paddleocr` 缺失返回 400；结果按 `auto:<tool_id>:<node_id>:<task>:<actual_engine>` 归属并写入指定标注集与 `source_node_id`；`image_source=preprocessed` 使用节点上游预处理链并把坐标映射回原图 |
| POST | `/api/detection/tasks` | 创建后台推理任务（非阻塞）：返回任务 `{id,status,progress,result,logs,mock,...}`；支持 `sample_ids/project_id/annotation_set_id/node_id/image_source/name/mock_interval/engine`；结果 `result` 含 `engine/requested_engine/fallback_reason` |
| GET | `/api/detection/tasks/{job_id}` | 推理任务状态/进度/结果（`result.total/processed/failed/total_results/failed_samples`） |
| POST | `/api/detection/tasks/{job_id}/cancel` | 取消推理任务（运行中协作式停止，已完成样本结果保留） |
| GET | `/api/detection/projects/{id}/inference-tasks` | 项目最近推理任务列表 |
| GET | `/api/sam/models` | SAM 2.1 模型目录（`sam2_tiny / sam2_small / sam2_base_plus / sam2_large`，返回权重目录 `backend/model_zoo/sam/` 与安装状态） |
| POST | `/api/sam/segment` | SAM 交互式辅助分割：按点提示（`[x,y,label]`，1 正/0 负）或框提示 `[x1,y1,x2,y2]` 返回原图坐标多边形；`engine=auto` 优先通过 others/yolo 的 ultralytics SAM 加载 `model_zoo/sam` 权重，缺失/失败回退 Mock 并返回 `fallback_reason`；`engine=mock` 强制 Mock |
| GET | `/api/models/catalog` | 统一模型目录（预置 SAM 模型、魔搭/HuggingFace/镜像/直链源信息、本地安装状态） |
| POST | `/api/models/download` | 启动模型下载任务（`model_id` 或自定义 `source/repo/file/url/category/filename/overwrite`），后台流式落盘到 `backend/model_zoo/` |
| GET | `/api/models/downloads` / `/api/models/downloads/{job_id}` | 下载任务列表 / 进度状态（`pending/running/success/failed/cancelled`、progress、downloaded/total） |
| POST | `/api/models/downloads/{job_id}/cancel` | 取消下载任务 |
| DELETE | `/api/models/file?category=&filename=` | 删除本地模型文件 |

### 5.5 导出 / 数据集

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/export/preview/{project_id}` | 导出统计预览（支持 `format`、`include_auto`、`node_id`、`source_set_ids`、`merge_sources`、`image_source`；按上游来源逐个返回统计/预处理链/回退提示/缓存派生图数量；PaddleOCR 含 `texts` 统计） |
| POST | `/api/export/dataset` | 同步导出 YOLO/COCO 数据集（`/api/export/yolo` 兼容别名，保留兼容） |
| POST | `/api/export/dataset/tasks` | 创建后台导出数据集任务（阶段进度/日志/取消，结果 `result` 为完整导出报告） |
| POST | `/api/export/paddleocr/tasks` | 创建后台 PaddleOCR 导出任务；`GET /api/export/tasks/{job_id}`、`POST .../cancel`、`GET /api/export/projects/{id}/export-tasks` |
| POST | `/api/export/paddleocr` | 同步导出 PaddleOCR det/rec 数据集（保留兼容；rec 按四点透视裁剪并支持 difficult） |
| GET | `/api/export/datasets/{project_id}` | 扫描项目 datasets 下的数据集与 manifest |
| POST | `/api/import/dataset` | 导入标准数据集（VOC/YOLO(det/seg/OBB/Pose/Classify)/COCO/PaddleOCR rec，支持自动识别、标签映射、跳过重复/覆盖导入） |

`/api/export/dataset` 请求字段：`project_id, output_dir, format(yolo_det|yolo_seg|yolo_obb|yolo_pose|yolo_cls|coco_det|coco_seg), image_source(original|preprocessed), include_auto, copy_images, val_ratio, test_ratio, seed, generate_configs, node_id, source_set_ids, merge_sources`。导出节点沿 `node_id` 的 `links` 向上游解析标注来源（显式 `source_set_ids` 优先），每个来源携带各自的节点级预处理链；单来源直接输出到 `<输出目录>/<格式>/`；多来源分别导出到 `<输出目录>/<格式>/<set_folder>/`（`set_folder` 为标注集 ID 的安全目录名），勾选 `merge_sources` 时合并到 `<输出目录>/<格式>/` 单个数据集。合并导出且 `image_source=preprocessed` 时要求各来源预处理链哈希一致，否则返回 400。manifest 记录 `source_set_ids` 与 `merge_sources`。

导出页提供「合并上游来源为单个数据集」勾选（`merge_sources`）：预览与导出可分别在各自子目录产出，或合并为单个数据集目录；同时 `export_dataset` 统一节点按 `format` 路由到 YOLO/COCO 或 PaddleOCR 导出任务（`paddleocr_det|paddleocr_rec`）。旧流程中的 `export_yolo/export_paddleocr` 节点在规范化时自动迁移到 `export_dataset`。

### 5.6 数据集合并

| 方法 | 路由 | 说明 |
|------|------|------|
| POST | `/api/merge/tasks` | 创建后台合并任务；`dataset_paths` 输入多个同类型数据集，`output_dir` 留空自动生成到项目 `datasets/merged_<类型>_<时间>` |
| GET | `/api/merge/tasks/{job_id}` | 合并任务状态/进度/日志/结果（`output_dir/exported_images/total_boxes/classes/splits/sources`） |
| POST | `/api/merge/tasks/{job_id}/cancel` | 取消合并任务（协作式检查点） |
| GET | `/api/merge/projects/{id}/merge-tasks` | 项目合并任务列表 |
| POST | `/api/merge/run` | 同步合并（调试/兼容） |

合并服务 `backend/services/dataset_merge.py` 支持 `yolo_det/yolo_seg/yolo_obb/yolo_pose/yolo_cls/coco_det/coco_seg/paddleocr_det/paddleocr_rec`：自动识别 manifest/目录格式，仅允许同类型合并；`class_strategy=union/strict`、`conflict_policy=rename/skip/overwrite`、`split_policy=keep/resplit`（`val_ratio/test_ratio/seed`）；合并结果写入标准目录与 `manifest.json`（记录来源与策略）。流程中执行 `merge_dataset` 节点会在完成后把输出目录自动绑定到后继 `model_train` 节点。

### 5.7 训练池

| 方法 | 路由 | 说明 |
|------|------|------|
| GET/POST | `/api/projects/{id}/jobs` | 任务列表（默认仅训练池任务，`include_infer=true` 可含推理任务）/创建训练任务（返回状态、进度、日志 `logs`、`mock`、`cancel_requested`、`result`） |
| GET | `/api/jobs/{job_id}` | 单个任务详情 |
| POST | `/api/jobs/{job_id}/cancel` | 取消任务：`pending` 直接取消；`running` 通过协作式取消事件停止并标记 `cancelled`（终态任务保持不变） |

工具层已合并为统一 `model_train` 节点：`params.framework` 选择 `yolo` 或 `paddleocr`，训练页按框架映射到 `train_yolo/train_paddleocr` 任务并加入训练池；流程执行训练节点时若已配置 `dataset_path` 则直接提交训练池任务（不阻塞等待训练完成），未配置时失败并提示先选择数据集。旧流程中的 `train_yolo/train_paddleocr` 节点自动迁移到 `model_train`。

训练池后端（`backend/services/job_service.py`）：单 worker 顺序执行；任务状态统一在 `backend/services/task_status.py`；`params.mock=true` 时运行 Mock 长训练（`mock_steps/mock_interval`，产物写入 `runs/job_<id>/mock/mock_result.json`），支持进度/日志/取消；真实 YOLO 训练接入 epoch 回调进度与取消检查，PaddleOCR 未接入时失败提示可使用 Mock 模式。

---

## 6. 数据集导出设计

### 6.1 输出目录约定

输出根目录后自动追加一级格式文件夹：

```
输出根目录/
├── yolo_det/     # YOLO 检测
├── yolo_seg/     # YOLO 实例分割
├── yolo_obb/     # YOLO 旋转框
├── yolo_pose/    # YOLO 姿态关键点
├── yolo_cls/     # YOLO 图像分类
├── coco_det/     # COCO 检测
├── coco_seg/     # COCO 实例分割
├── paddleocr_det/
└── paddleocr_rec/
```

默认输出根目录为 `项目目录/datasets/`。单来源或合并导出输出到 `<输出目录>/<格式>/`；多来源分别导出时在格式目录下按来源追加子目录 `<输出目录>/<格式>/<set_folder>/`。manifest 记录 `source_set_ids` 与 `merge_sources`。

### 6.2 YOLO 结构

```
yolo_det|yolo_seg|yolo_obb|yolo_pose/
├── images/{train,val,test}/
├── labels/{train,val,test}/     # det: class cx cy w h；seg: class x1 y1 ...；
│                                # obb: class x1 y1 x2 y2 x3 y3 x4 y4；pose: class cx cy w h + 关键点 x y v...
├── data.yaml                    # train/val/test 路径、nc/names；pose 含 kpt_shape: [K, 3]
├── classes.txt
├── validation.json / export_log.txt  # 导出前校验报告与可定位到样本的日志
└── manifest.json                # 格式、图片源、划分、类别、预处理链、校验摘要

yolo_cls/
├── {train,val,test}/<类别>/图片
├── data.yaml / classes.txt
└── manifest.json
```

### 6.3 COCO 结构

```
coco_det|coco_seg/
├── images/{train,val,test}/
├── annotations/
│   ├── instances_train.json
│   ├── instances_val.json
│   └── instances_test.json      # 有测试集时生成
├── configs/                     # generate_configs=true 时生成
│   ├── ultralytics_coco.yaml
│   └── mmdetection_README.md
├── validation.json / export_log.txt
└── manifest.json
```

- `file_name` 为相对 `images/` 的 `split/文件名`；
- `coco_seg` 输出 `bbox`、`segmentation`、`area`、`iscrowd` 等标准字段；
- 导出前校验覆盖空标注、坐标越界、非法类别（未声明标签）与极小框，问题以 `validation.json` 记录样本路径/标注 ID，并在 `export_log.txt` 按样本可定位输出。

### 6.4 划分与预处理图

- 按 `seed + 样本路径` 哈希稳定排序后切分，重复导出结果一致；
- `manifest.json` 记录 `splits.counts`、`splits.files`、`val_ratio/test_ratio/seed`；
- `image_source=preprocessed` 时按节点 `links` 解析各标注来源的上游预处理节点链，对原图执行链式处理并生成结果图，同时把标注坐标经组合仿射变换映射到结果图坐标系。缓存按稳定身份 `(sample_id, chain_hash)` 落在 `derived/chains/<chain_hash>/<sample_id>_<stem>.png`，元数据写入 `sample.meta_json["derived"][chain_hash]`，同一预处理链跨节点/来源复用。当前支持 `resize / rotate / gray / denoise / brightness` 的组合。

### 6.5 项目目录便携快照与项目导入

项目数据提交后由 SQLAlchemy Session 监听器自动同步便携快照到项目根目录，用于直接把项目文件夹压缩/拷贝到另一台电脑继续标注：

```
<项目根目录>/
├── project.json                     # 格式标记、项目元数据/流程/标签/标注集、样本清单与相对图片路径
├── annotations/sample_<id>.json     # 每个样本的标注列表（标注变更时增量更新）
└── images/                          # 样本图片便携副本（原图不在项目目录内时自动复制，重名自动加后缀）
```

- `project.json` 中 `format="ailabeling_project"`、`schema_version=1`；样本条目记录相对图片路径、原始路径、宽高、状态、元数据与标注侧车路径。
- 导入 API 支持项目文件夹或 `.zip` 压缩包（安全解压、拒绝路径穿越与符号链接、自动识别压缩包内的项目顶层目录）；默认复制到本地 `project/<唯一项目名>/`，也支持指定 `root_dir`。
- 导入时重建项目、流程、标签、标注集、样本与标注；样本路径重定向到新项目目录内的图片；`image_loader` 的图片目录与旧项目根目录下的流程路径自动重映射；与其他项目冲突的标注集 ID 自动生成新 ID 并同步更新流程节点与标注；缺失图片保留样本并给出警告。
- 重名项目自动追加 `_2`、`_3` 等后缀；导入后项目立即出现在首页列表，可双击打开继续标注，后续修改会继续同步新目录的快照。

---

## 7. 前端界面架构

### 7.1 主窗口布局

- 启动首页（内嵌主窗口，不再使用独立对话框）：上下 3:7 布局，上层展示软件信息；下层左右 3:7，左侧为已有项目列表（双击进入工作区）与底部「＋ 新建项目 / 导入项目 / 删除项目」按钮，右侧为「环境准备」面板（各环境依赖就绪状态、重新检查、勾选后一键安装缺失依赖，CUDA 默认不勾选；「模型下载」打开模型下载中心对话框，可从魔搭 ModelScope / HuggingFace / 镜像 / 官方直链一键下载模型到 `backend/model_zoo/`，显示列表/状态/进度并支持取消/删除）；无项目时提示点击「＋ 新建项目」创建，创建后在列表中双击跳转；删除项目前二次确认并可选择保留或同时删除本地目录；「导入项目」支持选择项目文件夹或 `.zip` 压缩包，导入后可继续标注；
- 新建项目对话框：输入项目名称并选择项目/流程模板（空白、YOLO 检测/分割/OBB/姿态/分类、OCR），创建时由后端带出任务类型、标签与流程节点；
- 菜单栏最前面的「主页」可随时保存待同步数据并返回启动首页；菜单栏不再单独提供「项目管理」菜单；
- 打开项目后切换为工作区，左侧 `QDockWidget`：项目切换、`▶ 执行`、`＋ 添加工具`、流程节点视图（单流程节点，拖拽/连线/右键编辑前后关系）；启动首页时隐藏该 Dock；
- 流程串行语义与节点状态：执行按 `(level, order)` 串行（层级从上到下、同层从左到右）；节点关系连线可配置：右键节点提供「上一个节点：…」「后一个节点：…」子菜单（候选按 `ports_compatible` 过滤，保证输入/输出类型兼容），可勾选/取消或「清除已选」重选前后节点，重选后画布箭头立即刷新并随 pipeline v3 `links` 持久化；空白处右键提供「刷新界面」，按显式连接关系做串并层级布局（串行纵向、分叉并列同层横向居中）并同步层级/顺序、重绘连线、清除选中与适应视图；节点卡片显示状态（`pending/running/success/failed/stale`，对应边框/状态圆点与 tooltip 详情）；右键节点支持「执行此节点」「执行到此节点（串行至此）」「清除节点状态」，失败时定位到节点名称/ID 与错误上下文并停止后续节点；节点参数变更使该节点及串行下游过期，流程结构变更使已执行节点过期，单节点重跑使未包含在本次执行内的下游过期；推理节点执行走后台推理任务并轮询进度；点击/激活标注或推理节点时自动切换 `RuntimeSession` 的活动 `annotation_set_id`；
- 右侧 `FlowWorkspace`：按节点 `kind/page` 路由到对应工具页；
- 底部状态栏：流程/标注操作消息、标注保存状态（保存中/已保存时间/保存失败已回滚）。

### 7.2 标注工作台（`AnnotationWorkbench`）

- **公共工具面板**：悬浮在画布顶部、背景透明，使用 Font Awesome 7 轮廓图标（本地 SVG 渲染，支持正常/悬停/选中/禁用配色），可折叠/展开；
- **公共工具集**：`select / rect / quad / obb / keypoint / cls / polygon / brush / eraser`，各页面通过 `enabled_tool_ids` 声明启用项，未启用项灰色禁用；
- **画布工具**：拖拽矩形、四点 OCR 框（自动转最小外接旋转矩形）、OBB 旋转框（四点取最小外接旋转矩形）、关键点（逐点点击，双击/Enter 完成）、图像分类（点击标注当前类别）、逐点多边形（双击/点击起点/Enter 完成）、手绘多边形画笔、点击/双击/Delete 删除、橡皮擦；选择模式下拖动标注移动、矩形 8 控制点缩放、多边形/四点框/OBB/关键点顶点拖动编辑、双击边插入顶点、`Alt+点击顶点` 删除顶点、落点/顶点吸附已有顶点与图像四角；`A/D` 切图、`V/R/Q/O/K/C/P/B/E` 工具快捷键、`Ctrl+D/Ctrl+R` 复制上一个标注、`Backspace/Delete` 删除、`Ctrl+Z` 撤销、`Ctrl+Y / Ctrl+Shift+Z` 重做；
- **右侧停靠面板**：`标签管理` 公共 Tab（非标注工具及 OCR 文本标注可隐藏）+ 各工具专属 Tab；整体可收起/展开，宽度按布局挤压画布；
- **OCR 文本标注**：只有单一「文本」输入项（文本即标注内容），不维护类别标签；页面隐藏标签管理 Tab，标注列表与画布角标直接显示文本；四点框点选完成后先计算四点最小面积外接旋转矩形，以旋转矩形四角作为标注坐标显示并保存；随后自动在标注框标签位置打开内联输入框，Enter/失焦提交并同步，Esc 取消；选择或四点框模式下点击已有 OCR 标签可再次编辑；右侧文本列表可点击选中/再次点击取消，选中项文本作为新画四点框的内联默认文本（未选中时为空），且「选择」工具下画布只显示选中文本的标注（未选中显示全部）；OCR 标注不计入项目标签列表、标签统计与标签过滤；
- **标签与状态筛选视图**：样本条左侧筛选面板提供「状态筛选」（全部状态/待标注/已标注/已跳过 + 各状态数量）与「类别筛选」，两者组合取交集；人工标注页右侧类别列表同样支持点击选中/再次点击取消；「选择」工具下只显示选中类别的标注，未选中或切换绘制工具时显示全部；筛选无匹配时显示专用空态提示；
- **标签选择链路与布局对齐**：人工标注页右侧「标注」类别列表包含项目全部标签（未使用标签计数为 0）并支持点击类别行切换新框默认标签；「标签管理」列表点击标签行同样同步当前默认标签并高亮选中，类别下拉变化会反向同步选中态；右侧类别列表底部与底部样本条按钮区域对齐（`SampleStrip` 根据首行尺寸动态设置 viewport 顶部边距）；
- **AI 预标注微调**：人工标注页与 OCR 标注页中 AI 标注（`auto:*`）解锁为可直接编辑：选择模式拖动/缩放/拖顶点/Alt 删顶点/双击边插点、OCR 标签内联改文本、橡皮擦或双击/Delete 删除、Ctrl+D 复制；首次修改（或删除）即转为人工标注（保留 `ann_id`，`producer=manual`、`locked=false`，进入撤销栈与批量同步，撤销可恢复 auto）；另提供「采纳本张 AI / 采纳全部 AI」按钮把未改动的 AI 标注批量转为人工；模型推理页仍只读展示 AI 结果；
- **SAM 交互式辅助**：人工标注页工具条新增「智能分割（SAM）」工具（`wand-sparkles` 图标，快捷键 `S`），画布左键点选正样本 / Ctrl 或 Shift 点为负样本 / 拖框提示，右键或 Esc 清除提示（显示绿正点、红负点与提示框）；右侧新增「AI 辅助」Tab，含模型下拉（SAM 2.1 Tiny / Small / Base+ / Large）、提示状态、「生成多边形」「清除提示」「用 SAM 精修选中」及「下载模型…」（打开模型下载中心）；生成结果写入人工多边形（走撤销/同步），精修可把选中矩形/多边形等替换为贴合轮廓的 manual 多边形；模型权重统一放 `backend/model_zoo/sam/`，未安装时使用 Mock；
- **画布行为**：面板折叠/展开、窗口缩放时图片保持居中；自动适应状态重新适配，手动缩放状态保持倍率居中；同路径刷新不重解码并保留缩放；
- **标注集与预处理预览**：人工标注 / OCR 标注页按当前活动节点标注集读写标注，并提供「预处理图预览」只读开关；仅当当前标注节点通过上游 `links` 连接了预处理节点时才可勾选（预处理工具位于标注工具下游时勾选禁用并提示原因）。预览调用 `/api/preprocess/preview` 在内存中生成 base64 图像（最长边降采样至 1600 并以 JPEG 返回，异步后台线程执行 + 防抖，过期请求按令牌丢弃），不落盘、不写样本缓存，按返回仿射映射叠加层，标注坐标真值仍为原图坐标；推理页支持「使用预处理图」并按节点标注集写入 AI 标注；预处理页提供「预览预处理效果」按钮在原始图片与当前节点预处理链内存预览之间切换（同样异步防抖），另提供「整批生成派生图」后台任务把派生图缓存到 `derived/chains/` 供下游预处理推理/导出复用；导出页按导出节点上游 `links` 选择标注来源并支持合并上游来源。

### 7.3 图片切换与绘制性能

- 切图仅刷新当前可见页面，不刷新隐藏页面；
- 同页切图只更新缩略图高亮/文字，不重建列表；
- 样本缩略图共享 LRU 缓存，使用 `QImageReader` 按目标尺寸解码；缩略图卡片底边与「所有类别 / 添加图片」按钮底边动态对齐；样本条先显示「加载中…」占位并异步加载缩略图，缺失/失败显示「加载失败」占位与 tooltip，点击可重试；工具面板支持搜索、最近使用（最多 6 个、持久化、搜索时隐藏），系统基座/引擎工具默认隐藏、显式显示时置灰禁用；
- `RuntimeSession` 仅保存轻量样本索引，当前样本/当前页通过 `/api/samples/details` 批量补全标注并做 LRU 缓存（上限 64）；
- 标签过滤走轻量列表 `label` 参数，标签用量统计走 `/label-stats`，避免遍历全部样本标注；
- 标注增删改本地即时生效，经 `AnnotationSyncQueue` 合并防抖后提交 batch 接口；同步失败自动重新拉取样本并回滚本地状态与撤销栈；
- 绘制/删除标注只做单次页面刷新。

---

## 8. 工具注册表

节点描述符字段：`id/name/group/category/kind/page/env/description/dependencies/params/inputs/outputs/produces/consumes`。`inputs/outputs` 声明端口类型集合（`samples/annotations/dataset/model`），用于链路类型校验：`image_loader` 输出 `samples`；预处理 `samples → samples`；标注/推理输出 `annotations`（并绑定 `annotation_set_id`）；导出 `annotations → dataset`；数据集合并 `dataset → dataset`；模型训练 `dataset → model`（无工具消费 `model`，训练节点天然无后继）。

| kind | 说明 | 典型工具 |
|------|------|---------|
| `source` | 数据源 | image_loader |
| `preprocess` | 传统预处理 | preprocess_resize/rotate/gray/denoise/brightness |
| `annotate` | 人工标注 | manual_label（统一人工标注：矩形/多边形/画笔/OBB/关键点/分类）, ocr_label |
| `infer` | AI 推理 | model_infer（统一模型推理：任务类型 + 模型下拉；Mock 按任务输出对应类型标注） |
| `export` | 数据集导出 | export_dataset（统一 YOLO / COCO / PaddleOCR det、rec） |
| `merge` | 数据集合并 | merge_dataset（多份同类型外部数据集合并，类别/重名/划分策略，支持后台任务） |
| `train` | 训练 | model_train（统一训练工具：framework=yolo/paddleocr，负责加入训练池） |

---

## 9. 启动与运行

### 9.1 依赖安装（envmanger）

```powershell
cd d:\Projects\AiLabeling
python -m envmanger list
python -m envmanger status              # 检查全部环境依赖（含缺失列表）
python -m envmanger check common ui
python -m envmanger install common ui
python -m envmanger install cuda              # 共享 Torch 运行时（自动检测 N 卡：GPU 版 / CPU 版）
python -m envmanger install others/yolo       # 自动复用 cuda 共享 torch，不重复安装
python -m envmanger install others/models    # 可选：HuggingFace / ModelScope SDK（下载中心本身用 common httpx）
python -m envmanger install all          # 一键安装全部缺失环境（cuda 自动选择 GPU/CPU torch）
python start.py --check-env              # 统一启动脚本：检查环境
python start.py --install-env            # 统一启动脚本：一键安装全部缺失依赖
```

每个环境独立 `site-packages/`，由 `envmanger` 注入 `sys.path`；缺失依赖默认自动安装（`ENVMANGER_AUTO_INSTALL=0` 可关闭）。启动首页右侧环境面板同样基于 `environment_report()` 展示状态并可勾选一键安装（后台线程执行，不阻塞界面）；cuda 环境状态会显示当前检测到的 GPU/CPU 版本。

**共享 torch 运行时**：`others/yolo` 等工具环境的 `requirements.txt` 首行声明 `# envmanger: shared-runtime`。安装时先以 `--no-deps` 安装工具包再自动补齐非共享传递依赖（跳过 `torch/torchvision/torchaudio`），这些共享包统一装到 `cuda` 环境。`cuda` 环境安装前会检测本机 NVIDIA 显卡：检测到则使用 `requirements.txt`（`--index-url https://download.pytorch.org/whl/cu128`，PyTorch>=2.7 / torchvision>=0.22，支持 RTX 50 系列 Blackwell/sm_120），否则使用 `requirements-cpu.txt`（CPU 版，同代版本）；`torch`/`pytorch` 等别名映射到 `cuda`。`ensure_environment(["others/yolo"])` / `activate_environment` 会自动把 `cuda` 环境放到工具环境前面的 `sys.path` 位置。

### 9.2 统一启动（推荐）

```powershell
python start.py                 # 确保 common/ui 环境 → 启动后端(127.0.0.1:8100) → 打开桌面前端
python start.py --port 8120     # 自定义端口（通过 AILABELING_API_URL 传给前端）
start.bat                       # Windows 快捷入口
```

### 9.3 分别启动后端 / 前端（开发调试）

```powershell
python -m backend.main --host 127.0.0.1 --port 8100 --reload
python -m frontend.main
```

### 9.4 数据库初始化与迁移

- SQLite 数据库文件为 `backend/data/ailabeling.db`（本地运行数据，不纳入 Git；`backend/data/*.db*` 已忽略）。
- 后端启动时自动执行 `init_db()`：建表、补充旧库缺失字段、建立/修正索引，无需手工脚本。
- 如需重置本地数据，停止后端后删除 `backend/data/ailabeling.db` 再启动即可自动重建。
- 旧版本数据库可直接启动迁移；分支字段已移除，新流程使用 schema v3；若历史数据存在重复 `ann_id`，迁移会自动去重后建立唯一索引。

### 9.5 运行测试

```powershell
python tests\test_e2e.py
python tests\test_new_features.py
python tests\test_p0_features.py
python tests\test_p0_frontend.py
python tests\test_p1_import.py
python tests\test_p1_complete.py
python tests\test_p1_canvas.py
python tests\test_p1_annotation_sets.py
python tests\test_p1_project_import.py
python tests\test_p1_tasks.py
python tests\test_p1_infer_tasks.py
python tests\test_p1_flow_status.py
python tests\test_p1_export_tasks.py
python tests\test_p1_sample_tool_ux.py
python tests\test_p2_engines.py
python tests\test_p4_prepare.py
python tests\test_p1_merge.py
```

---

## 10. 完整使用流程

```
步骤1: 启动后端与前端
步骤2: 选择/新建项目（项目目录含 images/derived/annotations/datasets/runs/models）
步骤3: 左侧搭建流程：加载图片 → 预处理 → 标注 → 推理 → 导出 → 训练
步骤4: 在标注页标注矩形/多边形/画笔/OCR 四点框，右侧管理标签与类别
步骤5: 可选：执行预处理生成派生图预览；添加「模型推理」节点，下拉选择任务
       （检测/分割/OBB/姿态/分类/OCR）与模型，执行 Mock 推理生成对应类型 AI 预标注
步骤6: 打开「导出数据集」节点，选择格式（YOLO/COCO/PaddleOCR det、rec）、图片来源（原图/预处理后）、
        val/test 比例与 seed → 导出数据集到 输出目录/<格式>/
步骤7: 打开「模型训练」节点选择框架（YOLO/PaddleOCR）、数据集与参数，加入训练池或让流程执行节点自动提交任务，后端 JobWorker 顺序执行
步骤8: 训练机需要合并多份同类型数据集时，添加「数据集合并」节点选择多个数据集目录并设置类别/重名/划分策略，执行后输出目录自动绑定到后继训练节点
```
