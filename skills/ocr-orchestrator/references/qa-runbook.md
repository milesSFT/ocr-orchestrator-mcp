# Visual QA & VLM Runbook (Phase 3)

## Visual QA Page Rendering (`ocr_render_qa_pages`)
- Call `ocr_render_qa_pages(job_id, pages=None, dpi=200)` after the job snapshot completes (ideally once `page_manifest.json` is ready on `completed` or `partial`).
- When `pages` is omitted, up to `max_pages_per_call` (5) high-risk pages are automatically sampled in priority order: `missing` -> `unverified` -> lowest `char_count` `ok` pages -> first/last page.
- Returned `png_path` artifacts reside inside `artifacts/<canonical_job_id>/qa_pages/` and are strictly pixel-clamped (`max_image_pixels`) and cached (`max_cached_qa_pages`). Never pass raw PDF bytes or base64 PNGs inside MCP tool arguments.

## OpenAI-Compatible VLM Backend (`openai_vlm`)
- Local or authorized cloud OpenAI `/chat/completions` vision models remain disabled by default in `providers.example.yaml`.
- Cloud VLM endpoints enforce `https://`, `egress_budget_ledger` limits, per-page HTTP-200 checkpoints, and `observation_unavailable` escalation on ambiguous post-send cloud timeouts (never silent double-billing).
- Truncated (`finish_reason == "length"`), refused, or unparseable VLM pages are recorded as `UNVERIFIED`, never fabricated as `OK` or `BLANK_PAGE`.
