import hashlib
from io import BytesIO

from App import hybrid_setup as setup


def test_repair_and_reuse_cache(tmp_path, monkeypatch):
    target = tmp_path / "model"
    target.write_bytes(b"broken")
    digest = hashlib.sha256(b"valid").hexdigest()
    requests = []

    def download(request, timeout):
        requests.append(request.full_url)
        return BytesIO(b"valid")

    monkeypatch.setattr(setup.urllib.request, "urlopen", download)
    for _ in range(2):
        setup.ensure_file(target, "repo/model", digest)
    assert target.read_bytes() == b"valid"
    assert len(requests) == 1


def test_failed_downloads_are_isolated(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("offline", "corrupt", "good")]
    digest = hashlib.sha256(b"valid").hexdigest()
    monkeypatch.setattr(setup, "assets", lambda: [(p, p.name, digest) for p in paths])

    def download(request, timeout):
        if request.full_url.endswith("offline"):
            raise OSError("offline")
        return BytesIO(b"bad" if request.full_url.endswith("corrupt") else b"valid")

    monkeypatch.setattr(setup.urllib.request, "urlopen", download)
    assert not setup.prepare()
    assert list(tmp_path.iterdir()) == [paths[2]]
