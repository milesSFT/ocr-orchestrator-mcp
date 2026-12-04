"""Contract and security boundary tests for MinerU Official Cloud v4 provider."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from ocr_orchestrator.config import ProviderConfig
from ocr_orchestrator.providers import (
    MineruCloudProvider,
    ProviderDefiniteError,
    ProviderSubmissionUnknownError,
)


def _build_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_cloud_provider_config_requires_cloud_egress_class() -> None:
    with pytest.raises(ValidationError, match="egress_class='cloud'"):
        ProviderConfig(kind="mineru_cloud_v4", egress_class="local")


@pytest.mark.asyncio
async def test_mineru_cloud_v4_3step_batch_headerless_put_and_zip_extract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_CLOUD_TEST_KEY", "sk-cloud-123")
    seen_put_content_type: list[str | None] = []

    result_zip = _build_zip_bytes(
        {
            "full.md": b"# Cloud OCR\n\n![chart](images/chart.png)",
            "sample_content_list.json": json.dumps(
                [{"type": "text", "text": "Cloud OCR", "page_idx": 0}]
            ).encode("utf-8"),
            "images/chart.png": b"CHARTPNG",
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v4/extract-results/batch/probe-health-check":
            assert request.headers.get("Authorization") == "Bearer sk-cloud-123"
            return httpx.Response(404, json={"code": -1, "msg": "not found"})

        if request.url.path == "/api/v4/file-urls/batch":
            body = json.loads(request.content.decode("utf-8"))
            assert body["model_version"] == "pipeline"
            assert body["files"][0]["name"] == "phase0_sample.pdf"
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "msg": "ok",
                    "data": {
                        "batch_id": "batch-xyz-1",
                        "file_urls": [
                            "https://mineru.oss-cn-shanghai.aliyuncs.com/upload/batch-xyz-1.pdf?sig=1"
                        ],
                    },
                },
            )

        if request.method == "PUT" and request.url.host == "mineru.oss-cn-shanghai.aliyuncs.com":
            lower_headers = {k.lower(): v for k, v in request.headers.items()}
            seen_put_content_type.append(lower_headers.get("content-type"))
            return httpx.Response(200)

        if request.url.path == "/api/v4/extract-results/batch/batch-xyz-1":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "msg": "ok",
                    "data": {
                        "batch_id": "batch-xyz-1",
                        "extract_result": [
                            {
                                "file_name": "phase0_sample.pdf",
                                "state": "done",
                                "full_zip_url": "https://cdn-mineru.openxlab.org.cn/pdf/res.zip",
                            }
                        ],
                    },
                },
            )

        if request.url.host == "cdn-mineru.openxlab.org.cn":
            return httpx.Response(200, content=result_zip)

        return httpx.Response(404)

    cfg = ProviderConfig(
        kind="mineru_cloud_v4",
        egress_class="cloud",
        base_url="https://mineru.net/api/v4",
        api_key_env="MINERU_CLOUD_TEST_KEY",
    )
    prov = MineruCloudProvider("mineru_cloud", cfg, transport=httpx.MockTransport(handler))
    try:
        probe = await prov.probe()
        assert probe.available is True
        assert probe.authenticated is True

        sub = await prov.submit_chunk(Path("data/samples/phase0_sample.pdf"))
        assert sub.remote_task_id == "batch-xyz-1"
        # Critical v4 contract: PUT must NOT include Content-Type header
        assert seen_put_content_type == [None]

        poll = await prov.poll_task("batch-xyz-1")
        assert poll.state == "completed"
        assert poll.output is not None
        assert "Cloud OCR" in poll.output.markdown
        assert poll.output.page_json == [{"type": "text", "text": "Cloud OCR", "page_idx": 0}]
        assert poll.output.images == {"images/chart.png": b"CHARTPNG"}

        cres = await prov.cancel_task("batch-xyz-1")
        assert cres.upstream_confirmed is False
    finally:
        await prov.aclose()


@pytest.mark.asyncio
async def test_mineru_cloud_put_timeout_unknown_and_untrusted_cdn_and_zip_traversal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_CLOUD_TEST_KEY", "sk-cloud-123")
    evil_zip = _build_zip_bytes({"../evil.txt": b"pwned"})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v4/file-urls/batch":
            body = json.loads(request.content.decode("utf-8"))
            if "evil_host" in body["files"][0]["name"]:
                url = "https://evil.attacker.com/upload.pdf"
            else:
                url = "https://mineru.oss-cn-shanghai.aliyuncs.com/upload/timeout.pdf"
            return httpx.Response(
                200, json={"code": 0, "data": {"batch_id": "b-1", "file_urls": [url]}}
            )
        if request.method == "PUT":
            raise httpx.ReadTimeout("Lost OSS PUT response", request=request)
        if request.url.path == "/api/v4/extract-results/batch/b-evil-zip":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "extract_result": [
                            {
                                "state": "done",
                                "full_zip_url": "https://cdn-mineru.openxlab.org.cn/evil.zip",
                            }
                        ]
                    },
                },
            )
        if request.url.path == "/api/v4/extract-results/batch/b-bad-cdn":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "extract_result": [
                            {
                                "state": "done",
                                "full_zip_url": "https://evil.attacker.com/res.zip",
                            }
                        ]
                    },
                },
            )
        if request.url.host == "cdn-mineru.openxlab.org.cn":
            return httpx.Response(200, content=evil_zip)
        return httpx.Response(404)

    cfg = ProviderConfig(
        kind="mineru_cloud_v4",
        egress_class="cloud",
        base_url="https://mineru.net/api/v4",
        api_key_env="MINERU_CLOUD_TEST_KEY",
    )
    prov = MineruCloudProvider("mineru_cloud", cfg, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(ProviderSubmissionUnknownError):
            await prov.submit_chunk(Path("data/samples/phase0_sample.pdf"))

        # Untrusted OSS host blocked before PUT
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            evil_name_pdf = Path(tmp) / "evil_host.pdf"
            evil_name_pdf.write_bytes(Path("data/samples/phase0_sample.pdf").read_bytes())
            with pytest.raises(ProviderDefiniteError, match="untrusted OSS upload host"):
                await prov.submit_chunk(evil_name_pdf)

        p_zip = await prov.poll_task("b-evil-zip")
        assert p_zip.state == "observation_unavailable"

        p_cdn = await prov.poll_task("b-bad-cdn")
        assert p_cdn.state == "observation_unavailable"
    finally:
        await prov.aclose()


def test_cloud_base_url_must_be_https() -> None:
    with pytest.raises(ValidationError, match="https:// base_url"):
        ProviderConfig(
            kind="mineru_cloud_v4",
            egress_class="cloud",
            base_url="http://mineru.net/api/v4",
        )


@pytest.mark.asyncio
async def test_mineru_cloud_adversarial_url_zip_bomb_probe_and_image_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_CLOUD_TEST_KEY", "sk-cloud-123")
    from ocr_orchestrator.pipeline.artifacts import IMAGE_FAILURE_WARNING_TOKENS

    # 1. Spoofed info.file_size ZIP bomb aborted via streaming decompression
    raw_zip = bytearray(_build_zip_bytes({"full.md": b"A" * 50_000}))
    # Patch local & central header uncompressed size to 10 bytes (0x0A000000 in LE) if needed,
    # and enforce a tight max_zip_uncompressed_bytes=4096 via ProviderConfig.
    bomb_cfg = ProviderConfig(
        kind="mineru_cloud_v4",
        egress_class="cloud",
        base_url="https://mineru.net/api/v4",
        api_key_env="MINERU_CLOUD_TEST_KEY",
        max_zip_uncompressed_bytes=4096,
        max_image_bytes=1024,
        max_images_per_chunk=2,
    )
    # Build multi-md, oversized image, and Windows drive-letter test archives
    deterministic_md_zip = _build_zip_bytes(
        {
            "aaa_notes.md": b"# wrong note",
            "full.md": b"",
            "images/huge.png": b"X" * 2048,
            "images/ok1.png": b"OK1",
            "images/ok2.png": b"OK2",
            "images/ok3.png": b"OK3",
        }
    )
    drive_zip = _build_zip_bytes({"C:/evil.png": b"PNG"})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v4/extract-results/batch/probe-health-check":
            return httpx.Response(429, json={"code": -1, "msg": "rate limited"})
        if request.url.path == "/api/v4/file-urls/batch":
            body = json.loads(request.content.decode("utf-8"))
            name = body["files"][0]["name"]
            if "badport" in name:
                u = "https://mineru.oss-cn-shanghai.aliyuncs.com:99999/up.pdf"
            elif "userinfo" in name:
                u = "https://user:pass@mineru.oss-cn-shanghai.aliyuncs.com/up.pdf"
            else:
                u = "https://mineru.oss-cn-shanghai.aliyuncs.com/up.pdf"
            return httpx.Response(
                200,
                json={"code": 0, "data": {"batch_id": "b-timeout-42", "file_urls": [u]}},
            )
        if request.method == "PUT":
            raise httpx.ReadTimeout("Lost OSS PUT response", request=request)
        if request.url.path == "/api/v4/extract-results/batch/b-det":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "extract_result": [
                            {
                                "state": "done",
                                "full_zip_url": "https://cdn-mineru.openxlab.org.cn/det.zip",
                            }
                        ]
                    },
                },
            )
        if request.url.host == "cdn-mineru.openxlab.org.cn":
            return httpx.Response(200, content=deterministic_md_zip)
        return httpx.Response(404)

    prov = MineruCloudProvider("mineru_cloud", bomb_cfg, transport=httpx.MockTransport(handler))
    try:
        # probe() 429 must NOT report available=True
        pr = await prov.probe()
        assert pr.available is False
        assert pr.accepting_tasks is False

        # batch_id preserved on PUT timeout
        with pytest.raises(ProviderSubmissionUnknownError, match="b-timeout-42"):
            await prov.submit_chunk(Path("data/samples/phase0_sample.pdf"))

        # InvalidURL / bad port & embedded userinfo rejected cleanly as ProviderDefiniteError
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            for fname in ("badport.pdf", "userinfo.pdf"):
                p = Path(tmp) / fname
                p.write_bytes(Path("data/samples/phase0_sample.pdf").read_bytes())
                with pytest.raises(ProviderDefiniteError) as exc_info:
                    await prov.submit_chunk(p)
                assert exc_info.value.retryable is False

        # Streaming uncompressed cap blocks ZIP bomb
        with pytest.raises(ProviderDefiniteError, match="max_zip_uncompressed_bytes"):
            prov._extract_safe_zip(bytes(raw_zip))

        # Drive-letter path rejected
        with pytest.raises(ProviderDefiniteError, match="traversal path"):
            prov._extract_safe_zip(drive_zip)

        # Empty full.md is NOT overwritten by aaa_notes.md; warnings match delivery gate tokens
        poll = await prov.poll_task("b-det")
        assert poll.state == "completed"
        assert poll.output is not None
        assert poll.output.markdown == ""
        assert any(
            any(tok in w for tok in IMAGE_FAILURE_WARNING_TOKENS) for w in poll.output.warnings
        )
    finally:
        await prov.aclose()
