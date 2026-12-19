"""Upload guards on /verify: an empty file and a file over the cap.

Before these fixes an empty upload was accepted, saved to disk and answered
with a 200 whose body was an error object, and the size cap was checked only
after the whole upload had been read into memory.

Run: pytest -q
"""
import io
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(REPO, "web")
for path in (REPO, WEB):
    if path not in sys.path:
        sys.path.insert(0, path)


@pytest.fixture()
def web(monkeypatch):
    """The FastAPI app with a key present, a clean rate-limit window and the
    heavy verification step stubbed, so these tests stay offline and fast."""
    import app as web_app
    from fastapi.testclient import TestClient

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("HVE_MAX_UPLOAD_BYTES", raising=False)
    # Current main also gates /verify on the local/private/offline LLM
    # configuration; clear it so the key above is the configuration under test.
    for name in ("HVE_PRIVATE", "HVE_OFFLINE", "HVE_LLM_BASE_URL", "HVE_LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    web_app._rate_buckets.clear()

    calls = []

    def fake_run(file_path, filename, suffix, source_type, databases=None, custom_database="", *args, **kwargs):
        # *args: current main also passes patient_wait and uploaded_refs.
        calls.append({"filename": filename, "suffix": suffix, "size": os.path.getsize(file_path)})
        return {"verdicts": [], "claims": []}

    monkeypatch.setattr(web_app, "_run_verification", fake_run)
    client = TestClient(web_app.app)
    return {"client": client, "module": web_app, "calls": calls}


def _upload(client, content: bytes, filename="paper.txt"):
    return client.post(
        "/verify",
        files={"file": (filename, io.BytesIO(content), "text/plain")},
        data={"source_type": "auto", "databases": "", "custom_database": ""},
    )


# ---- an empty upload ----

def test_empty_file_is_rejected_with_400(web):
    response = _upload(web["client"], b"")
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_whitespace_only_file_is_rejected_too(web):
    response = _upload(web["client"], b"   \n\t\n  ")
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_empty_file_never_reaches_the_verification_step(web):
    _upload(web["client"], b"")
    assert web["calls"] == []


def test_empty_file_is_not_left_on_disk(web, tmp_path, monkeypatch):
    made = []
    real = web["module"].tempfile.NamedTemporaryFile

    def spy(*args, **kwargs):
        handle = real(*args, **kwargs)
        made.append(handle.name)
        return handle

    monkeypatch.setattr(web["module"].tempfile, "NamedTemporaryFile", spy)
    _upload(web["client"], b"")
    assert made == []


# ---- a file over the cap ----

def test_file_over_the_default_cap_is_rejected_with_413(web, monkeypatch):
    monkeypatch.setenv("HVE_MAX_UPLOAD_BYTES", "1024")
    response = _upload(web["client"], b"x" * 2048)
    assert response.status_code == 413
    assert "too large" in response.json()["detail"].lower()


def test_the_cap_message_names_the_limit(web, monkeypatch):
    monkeypatch.setenv("HVE_MAX_UPLOAD_BYTES", "1024")
    response = _upload(web["client"], b"x" * 5000)
    assert "1024" in response.json()["detail"]


def test_a_file_exactly_at_the_cap_is_accepted(web, monkeypatch):
    monkeypatch.setenv("HVE_MAX_UPLOAD_BYTES", "1024")
    response = _upload(web["client"], b"a" * 1024)
    assert response.status_code == 200


def test_one_byte_over_the_cap_is_rejected(web, monkeypatch):
    monkeypatch.setenv("HVE_MAX_UPLOAD_BYTES", "1024")
    response = _upload(web["client"], b"a" * 1025)
    assert response.status_code == 413


def test_an_oversize_upload_is_rejected_before_it_is_staged(web, monkeypatch):
    monkeypatch.setenv("HVE_MAX_UPLOAD_BYTES", "4096")
    response = _upload(web["client"], b"a" * 200_000)
    assert response.status_code == 413
    assert web["calls"] == []


def test_the_read_stops_at_the_cap_instead_of_buffering_everything(web, monkeypatch):
    """Proves the chunked read: a stream far larger than the cap is only read
    up to the first chunk that crosses the limit."""
    import asyncio

    monkeypatch.setenv("HVE_MAX_UPLOAD_BYTES", "4096")
    module = web["module"]

    class FakeUpload:
        filename = "big.txt"
        def __init__(self, size):
            self.left = size
            self.consumed = 0
        async def read(self, n):
            take = min(n, self.left)
            self.left -= take
            self.consumed += take
            return b"a" * take

    class FakeRequest:
        client = type("C", (), {"host": "127.0.0.1"})()

    fake = FakeUpload(10_000_000)
    with pytest.raises(Exception) as caught:
        asyncio.run(module.verify_document(
            request=FakeRequest(), file=fake, source_type="auto", databases="", custom_database="",
        ))
    assert getattr(caught.value, "status_code", None) == 413
    # One chunk past the cap at most, never the whole 10 MB stream.
    assert fake.consumed <= 4096 + module._UPLOAD_CHUNK_BYTES
    assert fake.consumed < 10_000_000


def test_an_unparsable_cap_falls_back_to_the_default(web, monkeypatch):
    monkeypatch.setenv("HVE_MAX_UPLOAD_BYTES", "not-a-number")
    assert web["module"]._max_upload_bytes() == 26214400


def test_a_nonpositive_cap_falls_back_to_the_default(web, monkeypatch):
    monkeypatch.setenv("HVE_MAX_UPLOAD_BYTES", "0")
    assert web["module"]._max_upload_bytes() == 26214400


def test_a_configured_cap_is_used(web, monkeypatch):
    monkeypatch.setenv("HVE_MAX_UPLOAD_BYTES", "12345")
    assert web["module"]._max_upload_bytes() == 12345


# ---- behaviour that must not change ----

def test_a_normal_upload_still_reaches_verification(web):
    response = _upload(web["client"], b"A cited claim [1] with enough text to extract.\n\n[1] A. Author. A paper. 2020.\n")
    assert response.status_code == 200
    assert len(web["calls"]) == 1
    assert web["calls"][0]["size"] > 0


def test_a_missing_api_key_is_still_a_500(web, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    response = _upload(web["client"], b"A cited claim [1].\n\n[1] A. Author. A paper. 2020.\n")
    assert response.status_code == 500
    detail = response.json()["detail"]
    # Older wording said "no API key"; current main names OPENAI_API_KEY
    # through llm_config_error(). Either way it is a configuration 500.
    assert "API key" in detail or "OPENAI_API_KEY" in detail
