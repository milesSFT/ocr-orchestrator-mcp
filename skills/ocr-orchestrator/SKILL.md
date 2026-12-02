---
name: ocr-orchestrator
description: Discipline and polling runbook for calling the resident `ocr-orchestrator-mcp` Streamable HTTP service safely without timeouts, OOMs, or excessive status polling.
---

# OCR Orchestrator Companion Skill (Phase 1)

## Preconditions

- Only submit files residing inside the server's configured `allowed_import_roots` directory. Never pass secrets or out-of-root paths.
- Never pass or request raw PDF bytes or full Markdown text directly in tool arguments.

## Mandatory 5-Step Workflow

1. **Probe Backends First**:
   Call `ocr_probe_backends()` to verify `mineru_tianshu` (or configured backend) is healthy and check available concurrency slots.
2. **Inspect Before Submitting**:
   Call `ocr_inspect_document(file_path)` to confirm page count, encryption status, and recommended tier.
3. **Submit Asynchronous Job**:
   Call `ocr_submit_job(file_path, engine="auto", chunk_pages=25)` and record the returned `job_id`.
4. **Exponential-Backoff Polling Discipline**:
   Poll `ocr_job_status(job_id)` with backoff (`5s -> 10s -> 20s -> 30s` cap).
   - **STOP immediately** if `status` reaches `completed`, `partial`, `failed`, or `canceled`.
   - **STOP and escalate** if `submission_unknown_count > 0` (`submission_unknown`): never resubmit the chunk automatically.
5. **Paginated Reading & Structural Check**:
   Inspect `qa_summary.structural_integrity` first (check `missing` and `blank_page` counts), then read output slices via `ocr_read_result(job_id, offset=..., limit=32768)` until `eof == true`.
