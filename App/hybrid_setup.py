"""Install pinned hybrid search assets locally without sending catalog data."""
import hashlib
import http.client
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

from .config import setting
from .matching.algorithms.semantic import model as e5

CROSS_DIR = Path(__file__).resolve().parents[1] / ".cache/hybrid/cross"
CROSS_FILES = {
    "model_quint8_avx2.onnx": "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
}
CROSS_REPO = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CROSS_REV = "1427fd652930e4ba29e8149678df786c240d8825"


def assets():
    for name, digest in e5.FILES.items():
        yield e5.MODEL_DIR / name, f"{e5.REPOSITORY}/resolve/{e5.REVISION}/{name}", digest
    if setting("INVOICE_HYBRID_CROSS", "1") != "0":
        for name, digest in CROSS_FILES.items():
            remote = "onnx/" + name if name.endswith(".onnx") else name
            yield CROSS_DIR / name, f"{CROSS_REPO}/resolve/{CROSS_REV}/{remote}", digest


def ensure_file(target, remote, digest):
    if target.is_file() and e5._sha(target) == digest:
        return
    print(f"Hybrid search: downloading {target.name}...", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as out:
        tmp = Path(out.name)
    try:
        request = urllib.request.Request("https://huggingface.co/" + remote,
                                         headers={"User-Agent": "Product-Matcher-setup/1.0"})
        with urllib.request.urlopen(request, timeout=20) as source, tmp.open("wb") as dest:
            shutil.copyfileobj(source, dest, length=1024 * 1024)
        with tmp.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("SHA-256 mismatch")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def prepare():
    failures = 0
    for target, remote, digest in assets():
        try:
            ensure_file(target, remote, digest)
        except (OSError, ValueError, EOFError, http.client.HTTPException) as error:
            failures += 1
            print(f"Hybrid search: {target} unavailable ({error}). Retry on next start.", flush=True)
    return failures == 0


if __name__ == "__main__":
    raise SystemExit(0 if prepare() else 1)
