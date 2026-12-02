# 混合路由异步 OCR MCP 编排服务 — 修订版实施计划（v2.0）

> 结合第一轮架构对抗评审与第二轮交叉质证结论收敛而成。本方案定位为标准、干净的**单机/局域网常驻 Streamable HTTP 控制面**，零本地模型权重依赖，零 SSH 隧道耦合。

---

## 一、两轮审核意见收敛决策表

| 议题 | 一审意见 | 二审校准 | v2.0 最终收敛决策 |
|---|---|---|---|
| **SSH 隧道 / SSH 分片传输** | 建议删除 SSH 插件预留 | 明确建议删除 | **彻底移除**：不含任何 SSH tunnel 依赖与预留 |
| **进程模型与传输协议** | 常驻 Daemon + 自动拉起 + stdio 代理 + 多 Worker 租约 | 首版只做单常驻 HTTP 服务即可，无需自动拉起与多 Worker | **Phase 1 仅做单进程常驻 Streamable HTTP**（单一调度器）；Phase 2 按需补纯 HTTP 转发的薄 `stdio` 代理 |
| **SQLite 并发与落盘** | 租约 + 心跳 + 强制 Linux 原生盘 + 异步/进程池 | 单机单调度器不必引入复杂租约，但需短事务与避免跨网络锁 | **短事务（`BEGIN IMMEDIATE` + `busy_timeout`）+ 禁止跨网络持锁 + 经验证的本地文件系统**；CPU 密集任务放 `ProcessPoolExecutor` |
| **提交超时与重复计费** | 先存 `remote_task_id`，竞态取“先完成者胜” | 丢失响应时无 ID 可存，竞速会导致错误尝试覆盖结果 | **引入 `submission_unknown` 状态 + `generation`（代次）栅栏**：有 ID 才重挂接；无 ID 断连进入不确定态，严禁自动重投或转云 |
| **安全边界与防静默上云** | 路径白名单、`allow_cloud=false`、HTTP Bearer Token + Origin | 白名单不能替代交接协议；Agent 传参不可覆盖禁云策略 | **受控导入目录 + 服务端策略硬控 `allow_cloud`（默认 `false`）+ Bearer Token/Origin 校验** |
| **页级审计与 `pdfmux`** | `verify_extraction` 与 MinerU 对不齐，改用 `page_idx` 且前移到 Phase 1 | `page_idx` 同样需实证；拆分结构/内容/交付三类指标 | **Phase 1/2 不引入 `pdfmux`**；先用 Phase 0 探针实测后端页级输出，建立 `page_manifest.json` 拆分三层指标 |
| **显存保护与重试策略** | `vram_guard > 90%` 在 vLLM 下失效；防 3 层重试叠加 | 数值结论需实测，改为观测在途页数/排队/预算 + 单层重试 | **废弃 `vram_guard > 90%`**：改用每后端并发槽位 + 截止时间 + 页数/成本预算 + 全系统单层指数退避重试 |
| **PyMuPDF AGPL 许可** | 视为开工阻断项（P0） | 属于发布门禁而非本地 MVP 阻断 | **降级为 Phase 3 开源发布前门禁**：发布前按锁定依赖树决定采用 AGPL 或替换为 `pypdfium2` + `pypdf` |
| **依赖选型与顺序倒置** | 固定 FastMCP 包；Mock/CI/基础审计/最小 Skill 前移 | 认可并前置真实后端契约探针（Phase 0） | **锁定官方 `mcp` Python SDK（`mcp>=1.x`）**；新增 **Phase 0 契约验证原型**，将 Mock、CI、页清单与最小 Skill 前移到 Phase 1 |

---

## 二、端到端 Workflow 与分片状态机

```mermaid
flowchart TD
    subgraph SG_Client["1. MCP 客户端层"]
        C1["Antigravity CLI / Claude Code / Cursor / CherryStudio"]
    end

    subgraph SG_Control["2. 单进程常驻 Streamable HTTP 控制面 (Bearer Token + Origin 校验)"]
        T_Submit["ocr_submit_job / ocr_inspect_document (秒回 job_id)"]
        T_Query["ocr_job_status / ocr_list_jobs / ocr_cancel_job"]
        T_Read["ocr_read_result (权限校验 + 分页/限量读取)"]
        T_Probe["ocr_probe_backends (实时探活与槽位状态)"]
        T_QA["Phase 3: ocr_render_qa_pages (200DPI PNG 视觉抽检)"]
    end

    subgraph SG_Core["3. 异步导入、状态机与两阶段提交核心"]
        S_Gate["受控导入目录白名单 + 策略检查 (allow_cloud 默认 false)"]
        S_Snap["后台进程池: 不可变输入快照 + source_sha256 + params_hash"]
        S_DB["本地 SQLite (WAL + 短事务 + generation 代次栅栏)"]
        S_Sched["单一调度器: 25页分片 + 每后端并发槽位 + 单层重试"]
        S_Commit["两阶段提交: 暂存目录校验 -> 不可变发布 -> 带代次条件写 DB"]
    end

    subgraph SG_Compute["4. 黑盒计算面 (标准 HTTP / SDK, 零模型权重)"]
        P_Local["Phase 1 主通道: 本地 mineru-tianshu REST API"]
        P_Cloud["Phase 2 授权降级: MinerU-Ecosystem SDK (受预算与禁云约束)"]
        P_VLM["Phase 3 实证扩展: OpenAI-Compatible VLM (按槽位与延迟限流)"]
    end

    subgraph SG_QA["5. 分层质检与可追溯交付"]
        Q_Page["page_manifest.json: 结构完整性 (缺页/重页/空白页区分)"]
        Q_Post["确定性中文清洗: 去页眉/合续表/图片防冲突重命名 (从 raw 重跑)"]
        Q_Out["不可变产物包: raw + clean.md + page_manifest + qa_metrics.json"]
    end

    C1 -->|"Streamable HTTP /mcp"| T_Submit
    C1 --> T_Query
    C1 --> T_Read
    C1 --> T_Probe

    T_Submit --> S_Gate
    S_Gate -->|"校验通过: 立即写 accepted 返回 job_id"| S_DB
    S_DB --> S_Snap
    S_Snap --> S_Sched

    T_Probe -.->|"刷新健康度与可用槽位"| S_Sched
    S_Sched -->|"默认本地优先"| P_Local
    S_Sched -.->|"仅 allow_cloud=true 且未超预算"| P_Cloud
    S_Sched -.->|"Phase 3 指定场景"| P_VLM

    P_Local --> S_Commit
    P_Cloud --> S_Commit
    P_VLM --> S_Commit

    S_Commit -->|"拒绝旧代次迟到结果"| S_DB
    S_Commit --> Q_Page
    Q_Page --> Q_Post
    Q_Post --> Q_Out
    Q_Out --> T_Read
    Q_Out -.-> T_QA
```

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> submitting: 分配新 generation 与 attempt_id 并落库
    submitting --> running_remote: 收到 remote_task_id 并落库
    submitting --> submission_unknown: 发送超时或断连 (未拿到 remote_task_id)
    submitting --> failed_retryable: 明确连接拒绝或 5xx/429 (未受理)

    submission_unknown --> running_remote: 对端支持幂等键或查询且对账成功
    submission_unknown --> needs_decision: 无法对账 (禁止自动重投或转云)
    needs_decision --> pending: 显式策略或人工授权允许重试 (递增 generation)
    needs_decision --> failed_permanent: 人工或策略中止

    running_remote --> staging: 轮询成功并下载正文与图片资源
    running_remote --> failed_retryable: 远端明确失败或超过截止时间
    running_remote --> canceled: 收到取消 (标记本地停收并尝试远端取消)

    staging --> committed: 校验摘要与页清单通过且 generation 匹配
    staging --> discarded_stale: generation 已过期 (丢弃迟到结果)

    failed_retryable --> pending: 未超单层重试上限 (指数退避后递增 generation)
    failed_retryable --> failed_permanent: 超过最大尝试次数 (毒分片隔离)

    committed --> [*]
    failed_permanent --> [*]
    canceled --> [*]
    discarded_stale --> [*]
```

---

## 三、四条 P0 工程不变量

1. **区分“明确失败”与“结果不明（`submission_unknown`）”**：发送前落库 `attempt_id`、`generation` 与请求摘要；无 `remote_task_id` 断连进入 `submission_unknown`，对账失败时绝不自动重投或转云。
2. **两阶段可恢复提交 + 代次栅栏（Generation Fencing）**：产物先暂存校验再原子发布，数据库以 `WHERE chunk_id = ? AND current_generation = ?` 条件提交，拒绝旧尝试迟到覆盖；续跑键为 `(auth_scope, source_sha256, params_hash)`。
3. **受控导入目录 + 服务端硬性禁云策略**：所有路径经符号链接解析并限定在 `allowed_import_roots` 内；`allow_cloud` 默认 `false` 且禁止调用方覆盖 `cloud_denied_roots`；`ocr_submit_job` 秒回 `accepted`，重操作进后台进程池。
4. **三层质量指标严格拆分**：`page_manifest.json`（结构完整性：区分 `ok`/`blank_page`/`missing`/`unverified`）、内容风险信号（无真值标 `unknown`）与交付追溯各自独立。

---

## 四、分阶段路线（Phase 0–3）

- **Phase 0（契约验证原型）**：运行 `scripts/probe_mineru_tianshu.py` 对固定 digest 的真实 `mineru-tianshu` 镜像完成「提交 → 查询 → 取回正文与图片 → 映射页号」抓包验证，沉淀录制回放测试夹具。
- **Phase 1（单机单本地后端可靠 MVP）**：单一常驻 Streamable HTTP 服务（`mcp>=1.9`）+ SQLite 调度器 + 受控导入目录 + 本地 `mineru-tianshu` REST Provider + `MockProvider` 与 CI + 页清单 + 7 个最小工具 + 最小伴生 `SKILL.md`。
- **Phase 2（授权云端降级与有界预算）**：先对 `MinerU-Ecosystem` SDK 做阻塞/限额/错误码契约验证，再上线 `allow_cloud` 策略门控、每后端熔断与并发槽位、按页/成本硬上限与可选薄 `stdio` 转发代理。
- **Phase 3（按实证扩展质量与开源门禁）**：上线确定性中文后处理与 `ocr_render_qa_pages`（自定义规则版本化且永远从 `raw` 重跑），逐项实证评估 VLM、压缩门禁、DOCX 与 `pdfmux`，建立黄金语料集并完成许可证合规审查（PyMuPDF AGPL 决策）。
