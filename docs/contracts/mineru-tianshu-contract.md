# Phase 0 实测契约报告：`mineru-tianshu` REST API

本文档记录对本机 WSL2 Docker 部署的 `magicyuan876/mineru-tianshu` 真实镜像进行 Phase 0 联调抓包的实测契约，作为 Phase 1 `mineru_tianshu` Provider 实现与契约夹具的唯一依据。

原始探针输出见：[mineru-tianshu-probe-report.json](mineru-tianshu-probe-report.json)。

---

## 1. 已锁定的上游版本与镜像指纹

- **GitHub Commit SHA**：`46af54c0fd72d3363bd7c3b36c95fd1c0e8f46da`
- **镜像 Tag**：`ghcr.io/magicyuan876/tianshu-backend:2.2.1`
- **不可变 `RepoDigest`**：
  `ghcr.io/magicyuan876/tianshu-backend@sha256:3374481a036bc7dcd8c8504827c7b682664234837926213a8dd115b92c324b42`
- **推理硬件实测环境**：WSL2 Docker + `NVIDIA GeForce RTX 3090` (`cuda:0`)，`rustfs:1.0.1` 对象存储，`REDIS_QUEUE_ENABLED=false`（内置 SQLite 队列）。

---

## 2. 鉴权与网络访问契约

1. **匿名端点**：`GET /api/v1/health` 返回 `200 {"status": "healthy"}`；`GET /api/v1/openapi.json` 返回 `200`（`title: "MinerU Tianshu API"`, `version: "2.0.0"`）。
2. **受保护端点**：`/api/v1/queue/stats`、`/api/v1/tasks/*`、`/api/v1/files/output/*` 均强校验认证（未认证访问 `/api/v1/files/output/...` 实测返回 `401`）。
3. **JWT 登录**：`POST /api/v1/auth/login`（JSON `{"username", "password"}`）返回 `{"access_token", "token_type": "bearer", "expires_in": 3600}`，需处理 1 小时过期自动续签或优先使用长期 `X-API-Key`（`/api/v1/auth/apikeys`）。
4. **Windows 本地代理踩坑实证**：当宿主机存在 `ALL_PROXY=socks5://...` 时，`httpx.Client` 默认读取环境变量会因缺少 `socksio` 报错。Phase 1 本地/局域网 Provider 必须默认设置 `trust_env=False`（或按配置显式开启）。

---

## 3. 任务提交、查询、取消与结果契约

### 3.1 提交接口：`POST /api/v1/tasks/submit`
- **Content-Type**：`multipart/form-data`。
- **实测表单字段**（来自 `/api/v1/openapi.json` `Body_submit_task_api_v1_tasks_submit_post`）：
  - 必填：`file`
  - 核心参数：`backend`（默认 `"auto"`，可选 `"pipeline"` 等）、`method`（注意：**字段名是 `method`，不是 `parse_method`**）、`force_ocr`（`bool`）、`start_page` / `end_page`、`lang`、`priority`、`password`、`dump_content_list`（默认 `True`）、`dump_middle_json`（默认 `True`）、`dump_markdown`（默认 `True`）。
- **幂等性核实**：**服务端不提供 `idempotency_key` 参数**。实测验证了 P0-1 的必要性：一旦提交请求在获得 `task_id` 前超时断连，必须进入 `submission_unknown` 状态，严禁自动重投。
- **返回结构（`200`）**：`{"success": true, "task_id": "<uuid>", "status": "pending", "file_name": ..., "created_at": ..., "message": ..., "user_id": ...}`。

### 3.2 轮询与取回：`GET /api/v1/tasks/{task_id}?format=both`
- **完成态返回键**：
  - 顶层：`backend`, `completed_at`, `created_at`, `data`, `error_message`, `file_name`, `priority`, `result_path`, `retry_count`, `source_url`, `started_at`, `status`, `success`, `task_id`, `user_id`, `worker_id`
  - `data`：`content`（内联 Markdown 字符串）、`markdown_file`（如 `"result.md"`）、`has_images`（`bool`）、`pdf_path`（如 `"e57ebeebc9c04e6499ab850f395d3805/auto/result.pdf_layout.pdf"`）、`json_available`（`bool`）、`json_file`（如 `"result.json"`）、`json_content`（结构化列表）。
- **取消接口**：`POST /api/v1/tasks/{task_id}/cancel` 实测可用，返回 `200 {"success": true, "message": "Task cancelled"}`。
- **文件下载**：`GET /api/v1/files/output/{file_path}`（携带 Bearer Token / API Key）实测返回 `200` 与 `application/pdf`（`2008 bytes`）。

---

## 4. `page_idx` 与空白页结构映射实证

向 `mineru-tianshu` 提交 2 页测试 PDF（[phase0_sample.pdf](../../data/samples/phase0_sample.pdf)：第 1 页含两行文本，第 2 页为空白页），实测 `data.json_content` 返回：

```json
[
  {
    "type": "text",
    "text": "Clause 1.1: Phase 0 Contract Verification - Table Row 040302012 Page 1 has selectable text; Page 2 is intentionally blank.",
    "bbox": [111, 73, 789, 127],
    "page_idx": 0
  },
  {
    "type": "text",
    "text": "",
    "bbox": [0, 0, 1000, 1000],
    "page_idx": 1
  }
]
```

**对 Phase 1 `PageManifest` 审计器的直接指导意义**：
1. MinerU `page_idx` 为 **0-based**（对应 `local_page_index = page_idx + 1`）。
2. 合法空白页在 `result.json` 中**不会被静默丢弃**，而是产生一条 `text == ""` 且整页占位 `bbox == [0, 0, 1000, 1000]` 的记录；
3. 因此结构审计逻辑可以明确区分：
   - 存在有效文本/图片/表格块 → `PageStatus.OK`
   - 该 `page_idx` 仅含空文本块（`text.strip() == ""` 且无非文本块） → `PageStatus.BLANK_PAGE`
   - 期望范围 `0..chunk_pages-1` 中完全未出现该 `page_idx` → `PageStatus.MISSING`（触发结构完整性告警）。
