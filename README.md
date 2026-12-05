<div align="center">
  <img src="docs/assets/icon.png" alt="ocr-orchestrator-mcp icon" width="140" />
  <h1>ocr-orchestrator-mcp</h1>
  <p>Lightweight, zero-weight-coupled async hybrid-routing &amp; quality-gated OCR MCP control plane (Apache-2.0).</p>
  <p><code>Apache-2.0</code> · <code>Python >=3.11</code> · <code>Stateless Streamable HTTP MCP</code></p>
</div>

## Key Capabilities (Phase 1–3)

- **Single-process resident Streamable HTTP control plane** (using the official `mcp` Python SDK) — zero local PyTorch/CUDA weights, optional OAuth 2.1 Resource Server (`RFC 9728` + `HS256`/introspection), and thin stateless `ocr-orchestrator-stdio` forwarding proxy.
- **P0 Engineering Invariants**:
  1. Distinguish explicit failures from `submission_unknown` (never silently resubmit or escalate to cloud when remote acceptance is unknown).
  2. Two-phase recoverable commit with `generation` fencing (reject stale/late results; dedup scoped by `(auth_scope, source_sha256, params_hash)`).
  3. Controlled import roots with symlink resolution, server-enforced `allow_cloud: false` by default, circuit breakers, and hard daily/per-job cloud spend ledgers (`egress_budget_ledger`).
  4. Three-layer quality separation (`page_manifest.json` structural integrity, content risk signals, delivery traceability) plus deterministic versioned post-processing (`clean.md`), immutable `ocr-orchestrator-admin reprocess`, and pixel-bounded `ocr_render_qa_pages` (`pypdfium2`, zero AGPL dependencies).
- **Backends**:
  - Local `mineru-tianshu` REST API (`mineru_tianshu_rest`)
  - Official MinerU Cloud v4 (`mineru_cloud_v4`, authorized failover)
  - OpenAI-compatible VLM (`openai_vlm`, page-level HTTP-200 checkpoints & strict `UNVERIFIED` / `BLANK_PAGE` contracts)
  - Deterministic `MockProvider`

## Quick Start & Verification

```powershell
uv sync
uv run python scripts/audit_licenses.py
uv run python scripts/eval_golden_corpus.py --check
uv run ruff check .
uv run pytest -v
```

## Contract Probes

- **Local `mineru-tianshu`**: `uv run python scripts/probe_mineru_tianshu.py --base-url http://127.0.0.1:8000 --sample-pdf data/samples/phase0_sample.pdf`
- **MinerU Cloud v4**: `uv run python scripts/probe_mineru_cloud.py --sample-pdf data/samples/phase0_sample.pdf`
- **OpenAI-Compatible VLM**: `uv run python scripts/probe_openai_vlm.py --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen2.5-VL-7B-Instruct --sample-pdf data/samples/phase0_sample.pdf`

See [docs/plans/2026-12-02-ocr-orchestrator-v2.md](docs/plans/2026-12-02-ocr-orchestrator-v2.md) and [docs/plans/2026-12-04-phase3-implementation-plan.md](docs/plans/2026-12-04-phase3-implementation-plan.md) for architecture and implementation details.
