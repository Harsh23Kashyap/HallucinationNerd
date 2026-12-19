"""A structured-JSON upload must not make the server read local files.

The engine's documented `path` reference field is for the local CLI, where
the path names a file on the user's own machine. The same entry uploaded
to the web service would name a file on the server, and its contents would
be fed to the verifier as source text.
"""
import os
import sys

import verify_hallucinations as vh  # root engine; import before web/ joins the path

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "web"))


def test_uploaded_reference_cannot_read_local_files(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("LOCAL FILE CONTENT " * 10)
    article = {"id": "1", "path": str(secret)}
    # The web path passes allow_local_path=False: the file is not read.
    assert vh.parse_reference(article, allow_local_path=False) == ""
    # The local CLI keeps the documented path feature.
    assert "LOCAL FILE CONTENT" in vh.parse_reference(article)


def test_web_structured_input_disables_local_paths(monkeypatch):
    import app as web_app

    seen = {}

    def fake_verify(entry, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(vh, "verify_citations_for_question", fake_verify)
    web_app._verify_structured_input(
        [{"synopsis": "A claim [1].",
          "retrieved_articles": [{"id": "1", "path": "/etc/passwd"}]}])
    assert seen.get("allow_local_path") is False
