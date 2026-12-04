"""Operator administration CLI for resolving `submission_unknown` and `needs_decision` chunks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ocr_orchestrator.config import load_config
from ocr_orchestrator.store.sqlite_jobs import SqliteJobStore


def _assert_server_stopped_for_mutation(db_path: Path) -> None:
    """Refuse live DB mutations when the server process holds the instance lock file."""
    lock_path = db_path.with_suffix(".lock")
    if not lock_path.exists():
        return
    with lock_path.open("r+b") as fh:
        try:
            fh.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError as exc:
            raise RuntimeError(
                f"Refusing '{db_path.name}' mutation while server holds lock '{lock_path}'; "
                "stop the server before running resolve, then restart it."
            ) from exc


def run_admin_command(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one operator CLI subcommand against the configured SQLite state store."""
    if args.db_path is not None:
        target_db_path = args.db_path
        store = SqliteJobStore(target_db_path)
    else:
        cfg = load_config(args.config)
        target_db_path = cfg.storage.db_path
        store = SqliteJobStore(target_db_path)

    if args.command == "resolve":
        _assert_server_stopped_for_mutation(target_db_path)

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

    if args.command == "audit-log":
        entries = store.list_operator_audit(chunk_id=args.chunk_id, limit=args.limit)
        return {"count": len(entries), "entries": entries}

    raise ValueError(f"Unknown command '{args.command}'")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OCR Orchestrator operator admin CLI")
    parser.add_argument("--config", type=Path, default=Path("providers.yaml"))
    parser.add_argument("--db-path", type=Path, default=None, help="Override SQLite DB path")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list-unresolved", help="List submission_unknown and needs_decision chunks")

    res_p = sub.add_parser("resolve", help="Explicitly resolve an unresolved chunk")
    res_p.add_argument("--chunk-id", required=True)
    res_p.add_argument("--action", required=True, choices=["retry", "abort", "reconcile-id"])
    res_p.add_argument("--reason", required=True)
    res_p.add_argument("--remote-task-id", default=None)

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
