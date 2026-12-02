# ocr-orchestrator-mcp

Lightweight, zero-weight-coupled async hybrid-routing & quality-gated OCR MCP control plane.

## Design Principles

- **Single-process resident Streamable HTTP control plane** (using the official `mcp` Python SDK) — zero local PyTorch/CUDA weights and zero SSH tunnel coupling.
- **P0 Engineering Invariants**:
  1. Distinguish explicit failures from `submission_unknown` (never silently resubmit or escalate to cloud when remote acceptance is unknown).
  2. Two-phase recoverable commit with `generation` fencing (reject stale/late results; dedup scoped by `(auth_scope, source_sha256, params_hash)`).
  3. Controlled import roots with symlink resolution + server-enforced `allow_cloud: false` by default.
  4. Three-layer quality separation (`page_manifest.json` structural integrity, content risk signals, delivery traceability).

## Quick Start

```powershell
uv sync
uv run pytest -v
uv run ruff check .
```

## Phase 0: Contract Probe (`mineru-tianshu`)

When a local or LAN `mineru-tianshu` REST server is running, validate its exact endpoints and response structure before running Phase 1 workers:

```powershell
uv run python scripts/probe_mineru_tianshu.py --base-url http://127.0.0.1:8000 --sample-pdf path\to\sample.pdf --out data\tianshu_contract.json
```

See [docs/plans/2026-12-02-ocr-orchestrator-v2.md](docs/plans/2026-12-02-ocr-orchestrator-v2.md) for the full converged architecture and Phase 0–3 roadmap.
