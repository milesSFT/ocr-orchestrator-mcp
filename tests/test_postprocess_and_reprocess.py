"""Tests for deterministic versioned Chinese post-processing & immutable `admin reprocess`."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest

from ocr_orchestrator.cli import main as admin_main
from ocr_orchestrator.config import (
    OrchestratorConfig,
    PostprocessConfig,
    ProviderConfig,
    SecurityConfig,
    StorageConfig,
)
from ocr_orchestrator.pipeline.postprocess import (
    POSTPROCESS_RULES_VERSION,
    extract_header_footer_candidates,
    postprocess_markdown,
)
from ocr_orchestrator.pipeline.scheduler import JobScheduler
from ocr_orchestrator.providers.mock import MockProvider
from ocr_orchestrator.store import SqliteJobStore


def test_postprocess_protects_blocks_currency_subheadings_and_splits_tables_safely(
    tmp_path: Path,
) -> None:
    cdir = tmp_path / "chunk0"
    cdir.mkdir()
    cl_blocks = [
        {"page_idx": 0, "type": "text", "text": "机密技术规范\n第一段\n第 1 页"},
        {"page_idx": 1, "type": "text", "text": "机密技术规范\n第二段\n第 2 页"},
        {"page_idx": 2, "type": "text", "text": "机密技术规范\n第三段\n第 3 页"},
    ]
    (cdir / "content_list.json").write_text(
        json.dumps(cl_blocks, ensure_ascii=False), encoding="utf-8"
    )
    candidates = extract_header_footer_candidates([cdir], min_repeats=3)
    assert "机密技术规范" in candidates

    raw_md = "\n".join(
        [
            "机密技术规范",
            "**一、总体要求**",
            "本协议约定中文断行段落必须自动合",
            "并为一个自然句，而英文 Protocol",
            "Specification 应保留空格。",
            "",
            "合同报价为 $50 至 $100 元之间，不属于数学公式。",
            "",
            "第 1 页",
            "",
            "机密技术规范",
            "````markdown",
            "```python",
            "x = 1  ",
            "# 第 2 页  不应被删",
            "```",
            "````",
            "",
            "$$",
            "a + b = c",
            "$$",
            "",
            "![diagram](images/c0000_fig1.png)",
            "",
            "| 项目 | 数值 |",
            "| --- | --- |",
            "| A | 1 |",
            "",
            "第 2 页",
            "",
            "| 项目 | 数值 |",
            "| --- | --- |",
            "| B | 2 |",
            "",
            "| 独立表甲 | 列二 |",
            "| --- | --- |",
            "| X | 1 |",
            "",
            "| 独立表乙 | 列二 |",
            "| --- | --- |",
            "| Y | 2 |",
        ]
    )

    clean_md, report = postprocess_markdown(
        raw_md,
        config=PostprocessConfig(),
        header_footer_candidates=candidates,
    )
    assert report["rules_version"] == POSTPROCESS_RULES_VERSION
    assert report["merged_tables"] == 1
    # Repeated header & page numbers removed outside fences
    assert clean_md.count("机密技术规范") == 0
    assert "# 第 2 页  不应被删" in clean_md
    assert "x = 1  " in clean_md  # trailing spaces preserved inside code fence
    # Financial dollar amounts untouched
    assert "$50 至 $100 元之间" in clean_md
    # Bold subheading not merged with prose, CJK wrap merged cleanly
    assert "**一、总体要求**\n本协议约定中文断行段落必须自动合并为一个自然句" in clean_md
    assert "英文 Protocol\nSpecification" not in clean_md
    assert "Protocol Specification" in clean_md
    # Split table A+B merged; independent tables separated only by blank line stay apart
    assert "| A | 1 |\n| B | 2 |" in clean_md
    assert "| 独立表甲 | 列二 |" in clean_md and "| 独立表乙 | 列二 |" in clean_md
    assert "| X | 1 |\n| Y | 2 |" not in clean_md
    # Display math and image links intact
    assert "$$\na + b = c\n$$" in clean_md
    assert "![diagram](images/c0000_fig1.png)" in clean_md


@pytest.mark.asyncio
async def test_scheduler_clean_and_raw_variants_and_immutable_admin_reprocess(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    src = imports / "sample.pdf"
    shutil.copy2("data/samples/phase0_sample.pdf", src)

    cfg = OrchestratorConfig(
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "orchestrator.db",
            artifact_root=tmp_path / "artifacts",
            staging_root=tmp_path / "staging",
        ),
        providers={"mock": ProviderConfig(kind="mock", egress_class="local", poll_interval_s=0.01)},
    )
    sched = JobScheduler(cfg, providers={"mock": MockProvider("mock")}, use_process_pool=False)
    await sched.startup()
    try:
        sub = await sched.submit_job(auth_scope="local", raw_file_path=str(src), engine="mock")
        job_id = sub["job_id"]
        for _ in range(100):
            st = sched.get_job_status(auth_scope="local", job_id=job_id)
            if st["status"] == "completed":
                break
            await asyncio.sleep(0.02)
        assert st["status"] == "completed"
        assert st["clean_md_path"] is not None
        assert Path(st["clean_md_path"]).is_file()
        old_dir = Path(st["result_md_path"]).parent

        # Default variant="raw" keeps raw_merged.md parity; variant="clean" reads clean.md
        raw_res = sched.read_result(auth_scope="local", job_id=job_id)
        clean_res = sched.read_result(auth_scope="local", job_id=job_id, variant="clean")
        assert raw_res["served_variant"] == "raw"
        assert clean_res["served_variant"] == "clean"
        assert raw_res["content"] == Path(st["result_md_path"]).read_text(encoding="utf-8")

        # Cannot reprocess while live server holds lock
        assert (
            admin_main(["--db-path", str(cfg.storage.db_path), "reprocess", "--job-id", job_id])
            == 2
        )
    finally:
        await sched.shutdown()

    # After server stops: immutable reprocess creates a new final_v* dir and cleans old one
    capsys.readouterr()
    rc = admin_main(
        [
            "--db-path",
            str(cfg.storage.db_path),
            "--artifact-root",
            str(cfg.storage.artifact_root),
            "reprocess",
            "--job-id",
            job_id,
        ]
    )
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    new_dir = Path(rep["new_result_dir"])
    assert new_dir != old_dir
    assert new_dir.is_dir()
    assert not old_dir.exists()
    assert Path(rep["clean_md_path"]).is_file()
    store = SqliteJobStore(cfg.storage.db_path)
    updated_job = store.get_job_internal(job_id)
    assert updated_job is not None
    assert updated_job.result_dir == str(new_dir)
    assert updated_job.clean_md_path == rep["clean_md_path"]


def test_postprocess_remediations_sentinels_tables_indented_lists_and_cwd_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Raw OCR text with adversarial sentinel-like bytes, inline fence backticks, <tablet>,
    # indented lists, and different-header vs headless tables across a page boundary.
    adversarial_raw = "\n".join(
        [
            "正文含 \x00PP_BLK_999\x00 与 \x00PP_INL_0\x00 原文字符。",
            "```inline``` prose line after backticks",
            "<tablet> 药物说明",
            "第一行中文未完",
            "  - 缩进列表项不应被合并",
            "",
            "| 表头A | 值 |",
            "| --- | --- |",
            "| r1 | 1 |",
            "",
            "第 1 页",
            "",
            "| r2 | 2 |",
            "",
            "第 2 页",
            "",
            "| 不同表头B | 值 |",
            "| --- | --- |",
            "| r3 | 3 |",
        ]
    )
    clean_md, metrics = postprocess_markdown(adversarial_raw, config=PostprocessConfig())
    assert "\x00PP_BLK_999\x00" in clean_md and "\x00PP_INL_0\x00" in clean_md
    assert "<tablet> 药物说明" in clean_md
    assert "第一行中文未完\n  - 缩进列表项不应被合并" in clean_md
    # Headless row | r2 | 2 | merged into 表头A, while 不同表头B stayed strictly separate!
    assert "| r1 | 1 |\n| r2 | 2 |" in clean_md
    assert "| 不同表头B | 值 |\n| --- | --- |\n| r3 | 3 |" in clean_md
    assert metrics["merged_tables"] == 1

    # 2. Running `admin reprocess --db-path ...` in a CWD containing an unrelated `providers.yaml`
    # must NOT load `./providers.yaml`'s artifact_root!
    cwd_dir = tmp_path / "random_cwd"
    cwd_dir.mkdir()
    (cwd_dir / "providers.yaml").write_text(
        f"storage:\n  artifact_root: {tmp_path / 'wrong_root'}\n", encoding="utf-8"
    )
    monkeypatch.chdir(cwd_dir)

    real_root = tmp_path / "real_art"
    db_path = tmp_path / "real.db"
    st = SqliteJobStore(db_path)
    st.init_schema()
    from ocr_orchestrator.models import JobStatus

    job, _ = st.create_accepted_job(
        auth_scope="local",
        source_path="/imports/a.pdf",
        params_hash="ph",
        engine_family="mock",
        allow_cloud=False,
    )
    old_dir = real_root / job.job_id / "final_v1111"
    old_dir.mkdir(parents=True)
    (old_dir / "raw_merged.md").write_text("测试内容。\n", encoding="utf-8")
    (old_dir / "page_manifest.json").write_text(
        json.dumps({"job_id": job.job_id, "expected_pages": 1, "pages": []}), encoding="utf-8"
    )
    (old_dir / "qa_summary.json").write_text(
        json.dumps(
            {
                "structural_integrity": {"passed": True},
                "delivery_integrity": {"committed_chunks": 1, "total_chunks": 1},
            }
        ),
        encoding="utf-8",
    )
    st.finalize_job_snapshot(
        job_id=job.job_id, source_sha256="s1", snapshot_path="/snap.pdf", expected_pages=1
    )
    st.claim_verifying(job.job_id)
    st.commit_job_finalized(
        job.job_id,
        JobStatus.COMPLETED,
        result_dir=str(old_dir),
        result_md_path=str(old_dir / "raw_merged.md"),
        clean_md_path=None,
        page_manifest_path=str(old_dir / "page_manifest.json"),
        qa_summary_path=str(old_dir / "qa_summary.json"),
        structural_passed=True,
        delivery_passed=True,
    )

    capsys.readouterr()
    assert admin_main(["--db-path", str(db_path), "reprocess", "--job-id", job.job_id]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert Path(rep["new_result_dir"]).resolve().parent == (real_root / job.job_id).resolve()


def test_postprocess_inline_span_ascii_join_spacing() -> None:
    cfg = PostprocessConfig()
    cases = [
        ("中文调用 `foo`\nbar 接口。\n", "中文调用 `foo` bar 接口。\n"),
        ("中文公式 $x_1$\nvalue 说明。\n", "中文公式 $x_1$ value 说明。\n"),
        ("中文参数 foo\n`bar` 说明。\n", "中文参数 foo `bar` 说明。\n"),
        ("中文调用 `foo`\n接口不变。\n", "中文调用 `foo`接口不变。\n"),
    ]
    for raw_text, expected in cases:
        cleaned, _ = postprocess_markdown(raw_text, config=cfg)
        assert cleaned == expected

