"""Fetch a revision-pinned GGUF, verifying digest and size before publication."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request


# Hugging Face revision-pinned URL, byte count, Git LFS SHA-256.
MODELS = {
    "0.5B": (
        "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/"
        "41ba88dbac95fed2528c92514c131d73eb5a174b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        397808192,
        "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653",
    ),
    "1.5B": (
        "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/"
        "9eadc66189c7641e1ddd226b8267a9119b2ce2d4/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        986048768,
        "1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370",
    ),
    "3B": (
        "https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/"
        "f302c64a2269a69fb27b2f9473b362f5bb8e78d8/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        1929903264,
        "9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94",
    ),
    "7B": (
        "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/"
        "8911e8a47f92bac19d6f5c64a2e2095bd2f7d031/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        4683074240,
        "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423",
    ),
    "olmoe-2gib": (
        "https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF/resolve/"
        "02ab6ea6894a8418eb14f6d8ee1bfb08bd298080/olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
        4213512672,
        "8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f",
    ),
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
    url, length, sha = MODELS[size]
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
