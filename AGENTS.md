# Project Guardrails (`ocr-orchestrator-mcp`)

## Environment & Tooling
- Python environment is strictly bound to `uv` + `.venv`. Run tests and linters via `uv run pytest` and `uv run ruff check .`.
- Keep core control plane free of heavy ML/CUDA weights (`torch`, `vllm`, etc.).
- Keep code decoupled from any special cross-machine SSH tunnel or port-forwarding topologies.

## Four P0 Invariants (Non-Negotiable)
1. **Explicit Failure vs `submission_unknown`**:
   - Persist `attempt_id`, `generation`, `chunk_id`, and `request_digest` BEFORE sending any remote submit request.
   - If a request fails/times out before obtaining `remote_task_id` and reconciliation is unavailable, enter `submission_unknown` (`needs_decision`); NEVER auto-resubmit or silently escalate to cloud.
2. **Two-Phase Commit & Generation Fencing**:
   - Stage and verify artifacts before atomic publish; update `job_chunks` using `WHERE chunk_id = ? AND current_generation = ?`.
   - Reject late/stale attempts as `discarded_stale`. Scope dedup strictly to `(auth_scope, source_sha256, params_hash)`.
3. **Controlled Import Roots & Server-Enforced Cloud Policy**:
   - Canonicalize all input paths with symlink resolution and enforce `allowed_import_roots`.
   - `allow_cloud` defaults to `false`; server deny lists (`cloud_denied_roots`) cannot be overridden by caller/agent arguments.
4. **Three-Layer Quality Separation**:
   - Track structural integrity (`page_manifest.json`: `ok`, `blank_page`, `missing`, `unverified`), content risk signals, and delivery provenance separately. Never fabricate page-level pass verdicts.

## Code Quality
- Shallow nesting (`<= 3` levels); use early returns and small single-purpose functions.
- Short SQLite write transactions (`BEGIN IMMEDIATE`, `busy_timeout`), never held across network I/O.
