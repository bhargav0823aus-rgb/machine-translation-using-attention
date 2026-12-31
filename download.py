"""Download the public data this project uses. Nothing from it is stored in this repo."""
import os
import urllib.request
from pathlib import Path

DATA = Path(os.environ.get("DATA_DIR", Path(__file__).parent / "data"))
FILES = {
    "multi30k_train.jsonl": ("https://huggingface.co/datasets/bentrevett/multi30k/resolve/main/train.jsonl", 8),
    "multi30k_val.jsonl": ("https://huggingface.co/datasets/bentrevett/multi30k/resolve/main/val.jsonl", 2),
    "multi30k_test.jsonl": ("https://huggingface.co/datasets/bentrevett/multi30k/resolve/main/test.jsonl", 2),
}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (url, max_mb) in FILES.items():
        target = DATA / name
        if target.exists():
            print(f"{name}: already here")
            continue
        request = urllib.request.Request(url, headers={"User-Agent": "python-download"})
        with urllib.request.urlopen(request, timeout=60) as reply:
            body = reply.read(max_mb * 1_000_000 + 1)
        if len(body) > max_mb * 1_000_000:
            raise SystemExit(f"{name} is larger than the expected {max_mb} MB, so it was not saved")
        target.write_bytes(body)
        print(f"{name}: {len(body) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
