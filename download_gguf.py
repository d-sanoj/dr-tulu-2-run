"""Download the DR-Tulu2-4B Q4_K_M GGUF with resume support.

Uses the plain Hugging Face resolve URL (bypasses the XET token endpoint,
which disconnects from this VM). Resumes with HTTP Range if interrupted.
Verifies the GGUF magic bytes at the end.
"""

import os
import sys
import urllib.request

URL = (
    "https://huggingface.co/bartowski/allenai_DR-Tulu2-4B-GGUF/resolve/main/"
    "allenai_DR-Tulu2-4B-Q4_K_M.gguf"
)
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models",
                    "allenai_DR-Tulu2-4B-Q4_K_M.gguf")
CHUNK = 4 * 1024 * 1024


def main():
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    existing = os.path.getsize(DEST) if os.path.exists(DEST) else 0
    req = urllib.request.Request(URL, headers={"User-Agent": "dr-tulu2-run/1.0"})
    if existing:
        req.add_header("Range", f"bytes={existing}-")
        print(f"Resuming from byte {existing}", flush=True)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except Exception as e:
        print(f"FAILED to open URL: {type(e).__name__}: {e}", flush=True)
        sys.exit(1)
    status = resp.status
    print(f"HTTP {status}", flush=True)
    total = resp.headers.get("Content-Length")
    total = int(total) + existing if total else None
    mode = "ab" if (existing and status == 206) else "wb"
    if existing and status != 206:
        print("Server ignored Range; restarting from scratch", flush=True)
        existing = 0
    downloaded = existing
    with open(DEST, mode) as f:
        while True:
            try:
                chunk = resp.read(CHUNK)
            except Exception as e:
                print(f"READ FAILED at {downloaded} bytes: {type(e).__name__}: {e}", flush=True)
                print("Re-run this script to resume.", flush=True)
                sys.exit(2)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if total and downloaded % (256 * 1024 * 1024) < CHUNK:
                print(f"  {downloaded / 1e9:.2f} GB / {total / 1e9:.2f} GB", flush=True)
    print(f"DONE: {downloaded} bytes -> {DEST}", flush=True)
    with open(DEST, "rb") as f:
        magic = f.read(4)
    print("GGUF magic:", magic, "OK" if magic == b"GGUF" else "MISMATCH", flush=True)


if __name__ == "__main__":
    main()
