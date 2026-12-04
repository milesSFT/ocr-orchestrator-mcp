---
name: ocr-orchestrator
description: Discipline and polling runbook for calling the stateless `ocr-orchestrator-mcp` Streamable HTTP service safely with budget, circuit-breaker, visual QA, and post-processed output gates.
---

# OCR Orchestrator Companion Skill (Phase 3)

## Preconditions

- Only submit files residing inside the server's configured `allowed_import_roots` directory. Never pass secrets or out-of-root paths.
- Never pass or request raw PDF bytes, base64 images, or full Markdown text directly in tool arguments.
- Respect server cloud policy: local backends (`mineru_tianshu`, local `openai_vlm`) are always tried first; cloud failover (`mineru_cloud`, cloud `openai_vlm`) runs only when `allow_cloud=true`, allowed by server policy, not in `cloud_denied_roots`, local circuit is `open`, and cloud daily/per-job budgets allow it.

## Progressive-Disclosure Reference Resources

- `skill://ocr-orchestrator/references/postprocess-rules.md` — Deterministic `clean.md` rules, protected regions, and `ocr-orchestrator-admin reprocess` behavior.
- `skill://ocr-orchestrator/references/qa-runbook.md` — Visual QA page sampling (`ocr_render_qa_pages`) and `openai_vlm` safety/checkpoint contracts.

## Mandatory Workflow

1. **Probe Backends & Cloud Budget First**:
   Call `ocr_probe_backends()` to check `available`, `authenticated`, `circuit_state`, `available_slots`, and `cloud_budget`.
2. **Inspect Before Submitting**:
   Call `ocr_inspect_document(file_path)` to confirm page count, encryption status, recommended tier, and cloud policy flags.
3. **Submit Asynchronous Job**:
   Call `ocr_submit_job(file_path, engine="auto", chunk_pages=25)` and record the durable `job_id`.
4. **Exponential-Backoff Polling Discipline**:
   Poll `ocr_job_status(job_id)` with backoff (`5s -> 10s -> 20s -> 30s` cap).
   - **STOP immediately** if `status` reaches `completed`, `partial`, `failed`, or `canceled`.
   - **STOP and escalate** if `submission_unknown_count > 0` or `needs_decision_count > 0`: never resubmit automatically; operators resolve via `ocr-orchestrator-admin resolve`.
5. **Check QA Gates & Visual Spot-Check**:
   Inspect `structural_passed`, `delivery_passed`, and `qa_summary.structural_integrity`. For `partial` jobs or flagged low-confidence pages, call `ocr_render_qa_pages(job_id, pages=None, dpi=200)` to inspect bounded PNG snapshots.
6. **Paginated Reading (`clean` or `raw`)**:
   Prefer `ocr_read_result(job_id, offset=0, limit=32768, variant="clean")` when `clean_md_path` is present (or `variant="raw"` for byte-exact raw output) until `eof == true`.
