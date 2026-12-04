---
name: ocr-orchestrator
description: Discipline and polling runbook for calling the stateless `ocr-orchestrator-mcp` Streamable HTTP service safely with budget, circuit-breaker, and unknown-safety gates.
---

# OCR Orchestrator Companion Skill (Phase 2)

## Preconditions

- Only submit files residing inside the server's configured `allowed_import_roots` directory. Never pass secrets or out-of-root paths.
- Never pass or request raw PDF bytes or full Markdown text directly in tool arguments.
- Respect server cloud policy: local backends (`mineru_tianshu`) are always tried first; cloud failover (`mineru_cloud`) runs only when `allow_cloud=true`, allowed by server policy, not in `cloud_denied_roots`, local circuit is `open`, and cloud daily/per-job budgets allow it.

## Mandatory 5-Step Workflow

1. **Probe Backends & Cloud Budget First**:
   Call `ocr_probe_backends()` to check `available`, `authenticated`, `circuit_state`, `available_slots`, and `cloud_budget`.
2. **Inspect Before Submitting**:
   Call `ocr_inspect_document(file_path)` to confirm page count, encryption status, recommended tier, and `cloud_allowed_by_default` / `cloud_allowed_with_override`.
3. **Submit Asynchronous Job**:
   Call `ocr_submit_job(file_path, engine="auto", chunk_pages=25)` and record the returned durable `job_id`.
4. **Exponential-Backoff Polling Discipline**:
   Poll `ocr_job_status(job_id)` with backoff (`5s -> 10s -> 20s -> 30s` cap).
   - **STOP immediately** if `status` reaches `completed`, `partial`, `failed`, or `canceled`.
   - **STOP and escalate** if `submission_unknown_count > 0` or `needs_decision_count > 0`: never resubmit automatically; operators resolve via `ocr-orchestrator-admin resolve`.
5. **Paginated Reading & Structural/Delivery Check**:
   Inspect `structural_passed`, `delivery_passed`, and `qa_summary.structural_integrity` first, then read output slices via `ocr_read_result(job_id, offset=..., limit=32768)` until `eof == true`.
