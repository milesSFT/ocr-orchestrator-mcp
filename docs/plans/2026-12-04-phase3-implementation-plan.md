# OCR Orchestrator MCP — Phase 3 Implementation Plan (Converged v2.0)

> **For Claude:** Execute task-by-task using TDD, strict `uv` + `.venv` isolation, and read-only adversarial code review before commit. Do NOT push to GitHub.

**Goal:** Deliver Phase 3 empirical quality & compliance capabilities without violating any Phase 1/2 P0 engineering invariant: versioned deterministic Chinese Markdown post-processing (`clean.md`) with immutable `admin reprocess`, bounded visual QA page rendering (`ocr_render_qa_pages`), checkpointed OpenAI-compatible VLM fallback (`openai_vlm`), synthetic golden corpus regression checks, progressive-disclosure MCP skill resources, and an Apache-2.0 copyleft-free dependency gate (`pypdfium2` + `pillow`, removing `pymupdf`).

**Architecture:** All post-processing derives deterministically from immutable `raw_merged.md` + `content_list.json` page boundaries (`POSTPROCESS_RULES_VERSION = "v1"`), keeping `ocr_read_result(..., variant="raw")` 100% backwards-compatible while exposing `variant="clean"` and `clean_md_path`. `ocr_render_qa_pages` renders strictly from canonical snapshots under a serialized pixel-bounded `pypdfium2` lock. `openai_vlm` pre-validates reachability before task allocation, persists HTTP-200 page checkpoints to prevent duplicate cloud billing, emits strict `page_idx` (`BLANK_PAGE`/`UNVERIFIED`) records, and defers circuit-breaker success until poll settlement.

**Tech Stack:** Python >= 3.11, `uv`, `mcp>=1.9.0,<2` (stateless Streamable HTTP, no deprecated `experimental.enable_tasks`), `pydantic>=2.7`, `httpx>=0.27`, `pypdf>=5.1`, `pypdfium2>=4.30`, `pillow>=10.4`, SQLite WAL, pytest, ruff.

---

## Converged Tasks (Task 0 – Task 6)

### Task 0: Plan Persistence, Apache-2.0 License, Permissive PDF Renderer & License Audit Gate
- Create `LICENSE` (`Apache-2.0`), update `pyproject.toml` (`license = "Apache-2.0"`, remove `pymupdf` AGPL optional extra), and lock `pypdfium2>=4.30.0,<5` + `pillow>=10.4.0,<12` via `uv add`.
- Create `scripts/audit_licenses.py` parsing PEP 639 `License-Expression` (`OR`/`AND` SPDX evaluation), `Classifier`, and `License` headers against a permissive allowlist; block AGPL/GPL unless an allowed permissive `OR` branch applies.

### Task 1: Deterministic Chinese Post-Processing (`postprocess.py`), Artifacts Integration & Immutable `admin reprocess`
- Implement `src/ocr_orchestrator/pipeline/postprocess.py` (`POSTPROCESS_RULES_VERSION = "v1"`) with CommonMark variable-length code-fence protection, display math `$$...$$`, strict single-line non-currency `$...$`, image links, HTML tables, `content_list.json` cross-page header/footer extraction, broken-CJK-paragraph joining (preserving bold/numbered subheadings & ASCII spacing), and boundary-verified split table merging.
- Integrate into `artifacts.py` (`assemble_job_outputs` + `reprocess_final_dir`), `sqlite_jobs.py` (`clean_md_path` schema migration + `update_reprocessed_job`), `scheduler.py` (`variant="raw"|"clean"`, `clean_md_path` in `get_job_status`), `server.py` (`ocr_read_result` `variant` param), and `cli.py` (`ocr-orchestrator-admin reprocess` with `.lock` guard).

### Task 2: Visual QA Page Renderer (`qa_render.py` + `ocr_render_qa_pages`)
- Implement `src/ocr_orchestrator/pipeline/qa_render.py` using pre-render pixel estimation (`page.get_size()`) + DPI clamping, thread-safe locked `pypdfium2` calls, atomic PNG caching (`max_cached_qa_pages = 50`), and manifest-based auto-sampling (`missing` -> `unverified` -> lowest `char_count` -> ends).
- Add dedicated single-worker `_render_executor` in `JobScheduler` and register the 8th MCP tool `ocr_render_qa_pages`; update existing tool-count assertions (`7 -> 8`).

### Task 3: OpenAI-Compatible VLM Provider (`openai_vlm`) & Contract Probe
- Extend `ProviderConfig` (`model`, `vlm_render_dpi`, `vlm_max_tokens`, `vlm_page_concurrency`, `vlm_max_image_pixels`, `max_vlm_response_bytes`) and enforce HTTPS/userinfo/model invariants.
- Implement `src/ocr_orchestrator/providers/openai_vlm.py` with non-billing `GET /models` probe & pre-submit check, per-page HTTP-200 disk checkpoints (`staging_root/vlm_pages`), `page_idx` completeness (`BLANK_PAGE` / `vlm_unverified` -> `UNVERIFIED`), hallucinated image link neutralization, cloud `ReadTimeout` -> `observation_unavailable`, and clean `aclose()` task cancellation.
- Wire `defer_breaker_success_to_poll` and poll-time circuit-breaker settlement in `scheduler.py`, register `openai_vlm` in `server.py`, add disabled example in `providers.example.yaml`, and add `scripts/probe_openai_vlm.py`.

### Task 4: Synthetic Golden Corpus & CI Evaluation Gate
- Add 5 synthetic golden cases under `data/golden/` covering repeated headers/footers, wrapped Chinese prose, split vs unrelated tables, protected code/LaTeX/financial amounts/images, and blank/whitespace cases.
- Create `scripts/eval_golden_corpus.py` (`--check`) verifying `protected_block_preservation_rate == 1.0`, exact match, and bounded linear-space CER; wire `audit_licenses.py` and `eval_golden_corpus.py --check` into `.github/workflows/ci.yml`.

### Task 5: Progressive-Disclosure MCP Skill Resources & Documentation
- Add `skills/ocr-orchestrator/references/postprocess-rules.md` and `qa-runbook.md`, register static `@mcp.resource` handlers in `server.py` (with wheel-safe fallbacks), and update `skills/ocr-orchestrator/SKILL.md` and `README.md`.

### Task 6: Full Verification & Adversarial Code Review
- Verify `audit_licenses.py`, `eval_golden_corpus.py --check`, `ruff check .`, and `pytest -v` all pass (exit 0), then invoke `code-reviewer` for read-only adversarial audit prior to any commit (no `git push`).
