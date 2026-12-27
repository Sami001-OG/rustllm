"""Fetch a revision-pinned Qwen2.5 Instruct Q4_K_M GGUF, verifying before publication."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request


# Hugging Face revision, byte count, Git LFS SHA-256.
MODELS = {
    "1.5B": ("9eadc66189c7641e1ddd226b8267a9119b2ce2d4", 986048768,
             "1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370"),
    "3B": ("f302c64a2269a69fb27b2f9473b362f5bb8e78d8", 1929903264,
           "9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94"),
    "7B": ("8911e8a47f92bac19d6f5c64a2e2095bd2f7d031", 4683074240,
           "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423"),
}


def verify(stream, size, expected, dest=None):
    sha = hashlib.sha256()
    count = 0
    while chunk := stream.read(1024 * 1024):
        count += len(chunk)
        if count > size:
            raise ValueError("GGUF exceeds pinned size")
        sha.update(chunk)
        if dest is not None:
            dest.write(chunk)
    if count != size or sha.hexdigest() != expected:
        raise ValueError(f"GGUF verification failed: {count} bytes, SHA-256 {sha.hexdigest()}")


def fetch(size, path):
    revision, length, sha = MODELS[size]
    name = f"Qwen2.5-{size}-Instruct"
    url = f"https://huggingface.co/bartowski/{name}-GGUF/resolve/{revision}/{name}-Q4_K_M.gguf"
    print(f"{url}\nExpected: {length} bytes, SHA-256 {sha}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as src:
            verify(src, length, sha)
    else:
        if shutil.disk_usage(path.parent).free < length + 256 * 1024**2:
            raise OSError("Insufficient space for GGUF plus 256 MiB reserve")
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / "download"
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=120) as src, part.open("wb") as dest:
                        verify(src, length, sha, dest)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** (attempt + 1))
            part.replace(path)
    print(f"Verified {path}", flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fetch(args.size, args.output)
