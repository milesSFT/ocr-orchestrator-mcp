"""Operator administration CLI for resolving `submission_unknown` and `needs_decision` chunks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

from ocr_orchestrator.config import PostprocessConfig, load_config
from ocr_orchestrator.models import JobStatus
from ocr_orchestrator.pipeline.artifacts import (
    cleanup_unreferenced_artifacts,
    reprocess_final_dir,
)
from ocr_orchestrator.store.sqlite_jobs import SqliteJobStore


@contextmanager
def _hold_admin_mutation_lock(db_path: Path) -> Iterator[None]:
    """Hold an exclusive non-blocking file lock matching `JobScheduler` for mutations."""
    lock_path = db_path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+b")
    try:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            fh.write(b"0")
            fh.flush()
        fh.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        raise RuntimeError(
            f"Refusing '{db_path.name}' mutation while server holds lock '{lock_path}'; "
            "stop the server before running resolve or reprocess, then restart it."
        ) from exc

    try:
        yield
    finally:
        try:
            fh.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            fh.close()


def run_admin_command(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one operator CLI subcommand against the configured SQLite state store."""
    cfg = None
    if args.db_path is not None:
        target_db_path = args.db_path
        if args.config is not None:
            cfg = load_config(args.config)
        store = SqliteJobStore(target_db_path)
    else:
        cfg = load_config(args.config or Path("providers.yaml"))
        target_db_path = cfg.storage.db_path
        store = SqliteJobStore(target_db_path)

    lock_ctx = (
        _hold_admin_mutation_lock(target_db_path)
        if args.command in ("resolve", "reprocess")
        else nullcontext()
    )
    with lock_ctx:
        store.init_schema()

        if args.command == "list-unresolved":
            items = store.list_unresolved_chunks()
            return {"count": len(items), "chunks": items}

        if args.command == "resolve":
            return store.operator_resolve_chunk(
                chunk_id=args.chunk_id,
                action=args.action,
                reason=args.reason,
                remote_task_id=args.remote_task_id,
            )

        if args.command == "reprocess":
            job = store.get_job_internal(args.job_id)
            if job is None:
                raise KeyError(f"Unknown job_id: {args.job_id}")
            canon_id = job.canonical_job_id or job.job_id
            canon_job = store.get_job_internal(canon_id)
            if canon_job is None or canon_job.status not in (
                JobStatus.COMPLETED,
                JobStatus.PARTIAL,
            ):
                raise ValueError(
                    f"Job '{args.job_id}' must be completed or partial to reprocess."
                )
            if not canon_job.result_dir or not Path(canon_job.result_dir).is_dir():
                raise FileNotFoundError(f"Result directory missing for job '{canon_id}'.")
            old_final_dir = Path(canon_job.result_dir)
            artifact_root = (
                args.artifact_root
                if getattr(args, "artifact_root", None) is not None
                else (
                    cfg.storage.artifact_root
                    if cfg is not None
                    else old_final_dir.parent.parent
                )
            )
            expected_job_root = (artifact_root / canon_id).resolve(strict=False)
            if old_final_dir.resolve(strict=False).parent != expected_job_root:
                raise ValueError(
                    f"Result dir '{old_final_dir}' does not belong to artifact_root "
                    f"'{artifact_root}' for job '{canon_id}'."
                )
            chunks = store.get_chunks(canon_id)
            chunk_dirs = [Path(c.artifact_path) for c in chunks if c.artifact_path]
            pp_cfg = cfg.postprocess if cfg is not None else PostprocessConfig()
            new_dir, raw_md, clean_md, manifest_json, qa_json, delivery_ok = reprocess_final_dir(
                artifact_root=artifact_root,
                job_id=canon_id,
                old_final_dir=old_final_dir,
                chunk_dirs=chunk_dirs,
                postprocess_config=pp_cfg,
            )
            updated = store.update_reprocessed_job(
                canon_id,
                result_dir=str(new_dir),
                result_md_path=str(raw_md),
                clean_md_path=str(clean_md) if clean_md is not None else None,
                page_manifest_path=str(manifest_json),
                qa_summary_path=str(qa_json),
                delivery_passed=delivery_ok,
            )
            cleanup_unreferenced_artifacts(
                artifact_root,
                canon_id,
                set(chunk_dirs),
                new_dir,
            )
            return {
                "job_id": updated.job_id,
                "old_result_dir": str(old_final_dir),
                "new_result_dir": updated.result_dir,
                "clean_md_path": updated.clean_md_path,
                "delivery_passed": updated.delivery_passed,
            }

        if args.command == "audit-log":
            entries = store.list_operator_audit(chunk_id=args.chunk_id, limit=args.limit)
            return {"count": len(entries), "entries": entries}

        raise ValueError(f"Unknown command '{args.command}'")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OCR Orchestrator operator admin CLI")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--db-path", type=Path, default=None, help="Override SQLite DB path")
    parser.add_argument(
        "--artifact-root", type=Path, default=None, help="Override artifact root path"
    )

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list-unresolved", help="List submission_unknown and needs_decision chunks")

    res_p = sub.add_parser("resolve", help="Explicitly resolve an unresolved chunk")
    res_p.add_argument("--chunk-id", required=True)
    res_p.add_argument("--action", required=True, choices=["retry", "abort", "reconcile-id"])
    res_p.add_argument("--reason", required=True)
    res_p.add_argument("--remote-task-id", default=None)

    rep_p = sub.add_parser(
        "reprocess", help="Rebuild clean.md into a new immutable final_v* snapshot"
    )
    rep_p.add_argument("--job-id", required=True)

    aud_p = sub.add_parser("audit-log", help="Inspect audited operator resolution entries")
    aud_p.add_argument("--chunk-id", default=None)
    aud_p.add_argument("--limit", type=int, default=50)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_admin_command(args)
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
