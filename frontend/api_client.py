"""前端 API 客户端 —— 通过 HTTP 与后端 FastAPI 通信。"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx

DEFAULT_BASE_URL = os.environ.get(
    "AILABELING_API_URL", "http://127.0.0.1:8100"
)


class ApiClient:
    """后端 API 的 Python 客户端封装。"""

    def __init__(self, base_url: str = DEFAULT_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=30.0, trust_env=False)

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _get(self, path: str, **params) -> Any:
        r = self._client.get(self._url(path), params=params)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, json_data: Any = None, params: Optional[dict] = None) -> Any:
        r = self._client.post(self._url(path), json=json_data, params=params)
        r.raise_for_status()
        return r.json()

    def _put(self, path: str, json_data: Any = None) -> Any:
        r = self._client.put(self._url(path), json=json_data)
        r.raise_for_status()
        return r.json()

    def _delete(self, path: str, **params) -> Any:
        r = self._client.delete(self._url(path), params=params)
        r.raise_for_status()
        return r.json()

    # ================================================================== #
    # 项目
    # ================================================================== #
    def list_projects(self) -> list:
        return self._get("/api/projects")

    def create_project(self, name: str, template: str = "", root_dir: str = "") -> dict:
        body: Dict[str, Any] = {"name": name}
        if template:
            body["template"] = template
        if root_dir:
            body["root_dir"] = root_dir
        return self._post("/api/projects", body)

    def get_project(self, project_id: int) -> dict:
        return self._get(f"/api/projects/{project_id}")

    def update_project(self, project_id: int, **fields) -> dict:
        return self._put(f"/api/projects/{project_id}", fields)

    def import_project(self, source_path: str, name: str = "", root_dir: str = "") -> dict:
        body: Dict[str, Any] = {"source_path": source_path}
        if name:
            body["name"] = name
        if root_dir:
            body["root_dir"] = root_dir
        return self._post("/api/projects/import", body)

    def delete_project(self, project_id: int, delete_files: bool = False) -> dict:
        return self._delete(
            f"/api/projects/{project_id}",
            delete_files="true" if delete_files else "false",
        )

    def get_project_labels(self, project_id: int, annotation_set_id: Optional[str] = None) -> list:
        params: Dict[str, Any] = {}
        if annotation_set_id:
            params["annotation_set_id"] = annotation_set_id
        return self._get(f"/api/projects/{project_id}/labels", **params)

    def get_label_stats(self, project_id: int, annotation_set_id: Optional[str] = None) -> dict:
        params: Dict[str, Any] = {}
        if annotation_set_id:
            params["annotation_set_id"] = annotation_set_id
        return self._get(f"/api/projects/{project_id}/label-stats", **params)

    def add_project_label(self, project_id: int, name: str) -> dict:
        return self._post(f"/api/projects/{project_id}/labels", {"name": name})

    def delete_project_label(
        self, project_id: int, name: str, purge: bool = True,
        annotation_set_id: Optional[str] = None,
    ) -> dict:
        params: Dict[str, Any] = {"purge": purge}
        if annotation_set_id:
            params["annotation_set_id"] = annotation_set_id
        return self._delete(f"/api/projects/{project_id}/labels/{name}", **params)

    def update_pipeline(self, project_id: int, pipeline: dict) -> dict:
        return self._put(f"/api/projects/{project_id}/pipeline", pipeline)

    # ================================================================== #
    # 标注集
    # ================================================================== #
    def list_annotation_sets(self, project_id: int) -> list:
        return self._get(f"/api/projects/{project_id}/annotation-sets")

    def create_annotation_set(
        self, project_id: int, name: str = "", labels: Optional[List[str]] = None,
    ) -> dict:
        return self._post(f"/api/projects/{project_id}/annotation-sets", {
            "name": name,
            "labels": labels or [],
        })

    def update_annotation_set(
        self, project_id: int, set_id: str, name: Optional[str] = None,
        labels: Optional[List[str]] = None,
    ) -> dict:
        body: Dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if labels is not None:
            body["labels"] = labels
        return self._put(f"/api/projects/{project_id}/annotation-sets/{set_id}", body)

    def delete_annotation_set(self, project_id: int, set_id: str) -> dict:
        return self._delete(f"/api/projects/{project_id}/annotation-sets/{set_id}")

    # ================================================================== #
    # 样本
    # ================================================================== #
    def list_samples(
        self,
        project_id: int,
        status: Optional[str] = None,
        label: Optional[str] = None,
        annotation_set_id: Optional[str] = None,
        offset: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> list:
        params: Dict[str, Any] = {}
        if status:
            params["status"] = status
        if label:
            params["label"] = label
        if annotation_set_id:
            params["annotation_set_id"] = annotation_set_id
        if offset is not None:
            params["offset"] = int(offset)
        if limit is not None:
            params["limit"] = int(limit)
        return self._get(f"/api/projects/{project_id}/samples", **params)

    def get_samples_details(
        self, ids: List[int], annotation_set_id: Optional[str] = None
    ) -> list:
        body: Dict[str, Any] = {"ids": list(ids)}
        if annotation_set_id:
            body["annotation_set_id"] = annotation_set_id
        return self._post("/api/samples/details", body)

    def get_sample(self, sample_id: int, annotation_set_id: Optional[str] = None) -> dict:
        params: Dict[str, Any] = {}
        if annotation_set_id:
            params["annotation_set_id"] = annotation_set_id
        return self._get(f"/api/samples/{sample_id}", **params)

    def update_sample(self, sample_id: int, **fields) -> dict:
        return self._put(f"/api/samples/{sample_id}", fields)

    def delete_sample(self, sample_id: int) -> dict:
        return self._delete(f"/api/samples/{sample_id}")

    def scan_folder(self, project_id: int, folder: str, recursive: bool = True) -> list:
        return self._post(
            f"/api/projects/{project_id}/samples/scan",
            params={"folder": folder, "recursive": recursive},
        )

    # ================================================================== #
    # 标注
    # ================================================================== #
    def list_annotations(
        self, sample_id: int, annotation_set_id: Optional[str] = None
    ) -> list:
        params: Dict[str, Any] = {}
        if annotation_set_id:
            params["annotation_set_id"] = annotation_set_id
        return self._get(f"/api/samples/{sample_id}/annotations", **params)

    def create_annotation(self, sample_id: int, **fields) -> dict:
        return self._post(f"/api/samples/{sample_id}/annotations", fields)

    def delete_annotation(self, ann_id: str) -> dict:
        return self._delete(f"/api/annotations/{ann_id}")

    def clear_annotations(
        self, sample_id: int, producer: Optional[str] = None,
        annotation_set_id: Optional[str] = None,
    ) -> dict:
        params: Dict[str, Any] = {}
        if producer:
            params["producer"] = producer
        if annotation_set_id:
            params["annotation_set_id"] = annotation_set_id
        return self._delete(f"/api/samples/{sample_id}/annotations/clear", **params)

    def clear_project_annotations(
        self, project_id: int, producer: Optional[str] = None,
        annotation_set_id: Optional[str] = None,
    ) -> dict:
        params: Dict[str, Any] = {}
        if producer:
            params["producer"] = producer
        if annotation_set_id:
            params["annotation_set_id"] = annotation_set_id
        return self._delete(
            f"/api/projects/{project_id}/annotations/clear", **params
        )

    def batch_annotations(
        self,
        sample_id: int,
        upsert: Optional[List[dict]] = None,
        delete: Optional[List[str]] = None,
        annotation_set_id: Optional[str] = None,
    ) -> list:
        body: Dict[str, Any] = {"upsert": upsert or [], "delete": delete or []}
        if annotation_set_id:
            body["annotation_set_id"] = annotation_set_id
        return self._post(
            f"/api/samples/{sample_id}/annotations/batch",
            body,
        )

    # ================================================================== #
    # 检测
    # ================================================================== #
    def run_detection(
        self,
        tool_id: str = "model_infer",
        node_id: str = "",
        task: str = "detect",
        model: str = "",
        conf: float = 0.45,
        iou: float = 0.5,
        sample_ids: Optional[List[int]] = None,
        annotation_set_id: str = "default",
        image_source: str = "original",
        engine: str = "mock",
    ) -> list:
        return self._post("/api/detection/run", {
            "tool_id": tool_id,
            "node_id": node_id,
            "task": task,
            "model": model,
            "conf": conf,
            "iou": iou,
            "sample_ids": sample_ids or [],
            "annotation_set_id": annotation_set_id,
            "image_source": image_source,
            "engine": engine,
        })

    def clear_detection(
        self, sample_id: int, producer: str = "auto:model_infer:default:",
        annotation_set_id: str = "default",
    ) -> dict:
        return self._post("/api/detection/clear", params={
            "sample_id": sample_id,
            "producer": producer,
            "annotation_set_id": annotation_set_id,
        })

    # ================================================================== #
    # 后台推理任务（非阻塞，进度/取消/失败统计）
    # ================================================================== #
    def start_inference_task(
        self,
        project_id: int,
        tool_id: str = "model_infer",
        node_id: str = "",
        task: str = "detect",
        model: str = "",
        conf: float = 0.45,
        iou: float = 0.5,
        sample_ids: Optional[List[int]] = None,
        annotation_set_id: str = "default",
        image_source: str = "original",
        name: str = "",
        mock_interval: float = 0.0,
        engine: str = "mock",
    ) -> dict:
        return self._post("/api/detection/tasks", {
            "project_id": project_id,
            "tool_id": tool_id,
            "node_id": node_id,
            "task": task,
            "model": model,
            "conf": conf,
            "iou": iou,
            "sample_ids": sample_ids or [],
            "annotation_set_id": annotation_set_id,
            "image_source": image_source,
            "name": name,
            "mock_interval": mock_interval,
            "engine": engine,
        })

    def list_inference_engines(self) -> dict:
        return self._get("/api/detection/engines")

    def get_inference_task(self, job_id: int) -> dict:
        return self._get(f"/api/detection/tasks/{job_id}")

    def cancel_inference_task(self, job_id: int) -> dict:
        return self._post(f"/api/detection/tasks/{job_id}/cancel")

    def list_inference_tasks(self, project_id: int, limit: int = 20) -> list:
        return self._get(
            f"/api/detection/projects/{project_id}/inference-tasks",
            limit=limit,
        )

    # ================================================================== #
    # SAM 交互式辅助分割
    # ================================================================== #
    def list_sam_models(self) -> dict:
        return self._get("/api/sam/models")

    def sam_segment(
        self,
        sample_id: int,
        model: str = "sam2_tiny",
        points: Optional[List[List[float]]] = None,
        box: Optional[List[float]] = None,
        engine: str = "auto",
    ) -> dict:
        return self._post("/api/sam/segment", {
            "sample_id": sample_id,
            "model": model,
            "points": points or [],
            "box": box,
            "engine": engine,
        })

    # ================================================================== #
    # 统一模型下载中心
    # ================================================================== #
    def get_model_catalog(self) -> dict:
        return self._get("/api/models/catalog")

    def start_model_download(self, payload: dict) -> dict:
        return self._post("/api/models/download", payload)

    def list_model_downloads(self, limit: int = 50) -> list:
        return self._get("/api/models/downloads", limit=limit)

    def get_model_download(self, job_id: str) -> dict:
        return self._get(f"/api/models/downloads/{job_id}")

    def cancel_model_download(self, job_id: str) -> dict:
        return self._post(f"/api/models/downloads/{job_id}/cancel")

    def delete_model_file(self, category: str, filename: str) -> dict:
        return self._delete(
            "/api/models/file", category=category, filename=filename
        )

    # ================================================================== #
    # 预处理
    # ================================================================== #
    def preprocess_run(
        self,
        project_id: int,
        tool_id: str,
        params: dict,
        sample_ids: Optional[List[int]] = None,
        node_id: str = "",
    ) -> dict:
        return self._post("/api/preprocess/run", {
            "project_id": project_id,
            "tool_id": tool_id,
            "params": params or {},
            "sample_ids": sample_ids,
            "node_id": node_id,
        })

    def preprocess_node(
        self,
        project_id: int,
        node_id: str = "",
        sample_ids: Optional[List[int]] = None,
        use_cache: bool = True,
    ) -> dict:
        return self._post("/api/preprocess/node", {
            "project_id": project_id,
            "node_id": node_id,
            "sample_ids": sample_ids,
            "use_cache": use_cache,
        })

    def preview_preprocess_node(
        self,
        project_id: int,
        node_id: str = "",
        sample_id: int = 0,
        include_self: bool = True,
        max_size: int = 1600,
    ) -> dict:
        return self._post("/api/preprocess/preview", {
            "project_id": project_id,
            "node_id": node_id,
            "sample_id": sample_id,
            "include_self": include_self,
            "max_size": max_size,
        })

    def start_preprocess_task(
        self,
        project_id: int,
        node_id: str = "",
        sample_ids: Optional[List[int]] = None,
        use_cache: bool = True,
        mock_interval: float = 0.0,
    ) -> dict:
        return self._post("/api/preprocess/tasks", {
            "project_id": project_id,
            "node_id": node_id,
            "sample_ids": sample_ids,
            "use_cache": use_cache,
            "mock_interval": mock_interval,
        })

    def get_preprocess_task(self, job_id: int) -> dict:
        return self._get(f"/api/preprocess/tasks/{job_id}")

    def cancel_preprocess_task(self, job_id: int) -> dict:
        return self._post(f"/api/preprocess/tasks/{job_id}/cancel")

    def list_preprocess_tasks(self, project_id: int, limit: int = 20) -> list:
        return self._get(
            f"/api/preprocess/projects/{project_id}/preprocess-tasks",
            limit=limit,
        )

    # ================================================================== #
    # 导出
    # ================================================================== #
    def preview_export(
        self, project_id: int, include_auto: bool = False, format: str = "yolo_det",
        image_source: str = "original", node_id: str = "",
        source_set_ids: Optional[List[str]] = None, merge_sources: bool = False,
    ) -> dict:
        params: Dict[str, Any] = {
            "include_auto": include_auto,
            "format": format,
            "image_source": image_source,
            "node_id": node_id,
            "merge_sources": merge_sources,
        }
        if source_set_ids:
            params["source_set_ids"] = list(source_set_ids)
        return self._get(f"/api/export/preview/{project_id}", **params)

    def export_dataset(
        self,
        project_id: int,
        output_dir: str = "",
        include_auto: bool = False,
        copy_images: bool = True,
        format: str = "yolo_det",
        image_source: str = "original",
        val_ratio: float = 0.2,
        test_ratio: float = 0.0,
        seed: int = 42,
        generate_configs: bool = False,
        node_id: str = "",
        source_set_ids: Optional[List[str]] = None,
        merge_sources: bool = False,
    ) -> dict:
        return self._post("/api/export/dataset", {
            "project_id": project_id,
            "output_dir": output_dir,
            "include_auto": include_auto,
            "copy_images": copy_images,
            "format": format,
            "image_source": image_source,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "seed": seed,
            "generate_configs": generate_configs,
            "node_id": node_id,
            "source_set_ids": list(source_set_ids or []),
            "merge_sources": merge_sources,
        })

    def export_yolo(
        self,
        project_id: int,
        output_dir: str = "",
        include_auto: bool = False,
        copy_images: bool = True,
        format: str = "yolo_det",
        image_source: str = "original",
        val_ratio: float = 0.2,
        test_ratio: float = 0.0,
        seed: int = 42,
        generate_configs: bool = False,
        node_id: str = "",
        source_set_ids: Optional[List[str]] = None,
        merge_sources: bool = False,
    ) -> dict:
        return self.export_dataset(
            project_id=project_id,
            output_dir=output_dir,
            include_auto=include_auto,
            copy_images=copy_images,
            format=format,
            image_source=image_source,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            generate_configs=generate_configs,
            node_id=node_id,
            source_set_ids=source_set_ids,
            merge_sources=merge_sources,
        )

    def export_paddleocr(
        self,
        project_id: int,
        output_dir: str = "",
        mode: str = "det",
        include_auto: bool = False,
        copy_images: bool = True,
        image_source: str = "original",
        node_id: str = "",
        source_set_ids: Optional[List[str]] = None,
        merge_sources: bool = False,
    ) -> dict:
        return self._post("/api/export/paddleocr", {
            "project_id": project_id,
            "output_dir": output_dir,
            "mode": mode,
            "include_auto": include_auto,
            "copy_images": copy_images,
            "image_source": image_source,
            "node_id": node_id,
            "source_set_ids": list(source_set_ids or []),
            "merge_sources": merge_sources,
        })

    def list_datasets(self, project_id: int) -> list:
        return self._get(f"/api/export/datasets/{project_id}")

    # ------------------------------------------------------------------ #
    # 后台导出任务（非阻塞 + 阶段进度 + 取消）
    # ------------------------------------------------------------------ #
    def start_export_dataset_task(
        self,
        project_id: int,
        output_dir: str = "",
        include_auto: bool = False,
        copy_images: bool = True,
        format: str = "yolo_det",
        image_source: str = "original",
        val_ratio: float = 0.2,
        test_ratio: float = 0.0,
        seed: int = 42,
        generate_configs: bool = False,
        node_id: str = "",
        source_set_ids: Optional[List[str]] = None,
        merge_sources: bool = False,
    ) -> dict:
        return self._post("/api/export/dataset/tasks", {
            "project_id": project_id,
            "output_dir": output_dir,
            "include_auto": include_auto,
            "copy_images": copy_images,
            "format": format,
            "image_source": image_source,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "seed": seed,
            "generate_configs": generate_configs,
            "node_id": node_id,
            "source_set_ids": list(source_set_ids or []),
            "merge_sources": merge_sources,
        })

    def start_export_paddleocr_task(
        self,
        project_id: int,
        output_dir: str = "",
        mode: str = "det",
        include_auto: bool = False,
        copy_images: bool = True,
        image_source: str = "original",
        node_id: str = "",
        source_set_ids: Optional[List[str]] = None,
        merge_sources: bool = False,
    ) -> dict:
        return self._post("/api/export/paddleocr/tasks", {
            "project_id": project_id,
            "output_dir": output_dir,
            "mode": mode,
            "include_auto": include_auto,
            "copy_images": copy_images,
            "image_source": image_source,
            "node_id": node_id,
            "source_set_ids": list(source_set_ids or []),
            "merge_sources": merge_sources,
        })

    def get_export_task(self, job_id: int) -> dict:
        return self._get(f"/api/export/tasks/{job_id}")

    def cancel_export_task(self, job_id: int) -> dict:
        return self._post(f"/api/export/tasks/{job_id}/cancel")

    def list_export_tasks(self, project_id: int, limit: int = 20) -> list:
        return self._get(
            f"/api/export/projects/{project_id}/export-tasks", limit=limit
        )

    # ------------------------------------------------------------------ #
    # 后台数据集合并任务（非阻塞 + 进度 + 取消）
    # ------------------------------------------------------------------ #
    def start_merge_task(
        self,
        project_id: int,
        dataset_paths: list,
        output_dir: str = "",
        copy_images: bool = True,
        class_strategy: str = "union",
        conflict_policy: str = "rename",
        split_policy: str = "keep",
        val_ratio: float = 0.2,
        test_ratio: float = 0.0,
        seed: int = 42,
        mock_interval: float = 0.0,
    ) -> dict:
        return self._post("/api/merge/tasks", {
            "project_id": project_id,
            "dataset_paths": list(dataset_paths or []),
            "output_dir": output_dir,
            "copy_images": copy_images,
            "class_strategy": class_strategy,
            "conflict_policy": conflict_policy,
            "split_policy": split_policy,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "seed": seed,
            "mock_interval": mock_interval,
        })

    def get_merge_task(self, job_id: int) -> dict:
        return self._get(f"/api/merge/tasks/{job_id}")

    def cancel_merge_task(self, job_id: int) -> dict:
        return self._post(f"/api/merge/tasks/{job_id}/cancel")

    def list_merge_tasks(self, project_id: int, limit: int = 20) -> list:
        return self._get(
            f"/api/merge/projects/{project_id}/merge-tasks", limit=limit
        )

    def import_dataset(
        self,
        project_id: int,
        source_path: str,
        format: str = "auto",
        label_map: Optional[dict] = None,
        replace_existing: bool = False,
        annotation_set_id: str = "default",
    ) -> dict:
        return self._post("/api/import/dataset", {
            "project_id": project_id,
            "source_path": source_path,
            "format": format,
            "label_map": label_map or {},
            "replace_existing": replace_existing,
            "annotation_set_id": annotation_set_id,
        })

    # ================================================================== #
    # 训练任务（训练池）
    # ================================================================== #
    def list_jobs(self, project_id: int) -> list:
        return self._get(f"/api/projects/{project_id}/jobs")

    def create_job(
        self,
        project_id: int,
        job_type: str,
        dataset_path: str,
        params: Optional[dict] = None,
        name: str = "",
    ) -> dict:
        return self._post(f"/api/projects/{project_id}/jobs", {
            "name": name,
            "job_type": job_type,
            "dataset_path": dataset_path,
            "params": params or {},
        })

    def cancel_job(self, job_id: int) -> dict:
        return self._post(f"/api/jobs/{job_id}/cancel")

    def get_job(self, job_id: int) -> dict:
        return self._get(f"/api/jobs/{job_id}")

    # ================================================================== #
    # 工具注册表
    # ================================================================== #
    def list_tool_groups(self) -> list:
        return self._get("/api/tools/groups")

    def list_tool_registry(self) -> dict:
        return self._get("/api/tools/registry")

    def list_templates(self) -> list:
        return self._get("/api/tools/templates")

    def get_tool(self, tool_id: str) -> dict:
        return self._get(f"/api/tools/{tool_id}")

    # ================================================================== #
    # 健康检查
    # ================================================================== #
    def health_check(self) -> dict:
        return self._get("/api/health")


_api_client: Optional[ApiClient] = None


def get_api_client() -> ApiClient:
    global _api_client
    if _api_client is None:
        _api_client = ApiClient()
    return _api_client


def set_api_client(client: ApiClient) -> None:
    global _api_client
    _api_client = client