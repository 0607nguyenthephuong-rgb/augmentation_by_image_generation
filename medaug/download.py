"""Download the NPZ file in chunks and verify its MD5 checksum before installing it."""

import re
import shutil
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

from .files import sha

BLOCK = 8 * 1024**2


def _transfer(url: str, tmp: Path):
    start, total = 0, None
    with tmp.open("wb") as dest:
        while total is None or start < total:
            end = start + BLOCK - 1
            if total is not None:
                end = min(end, total - 1)
            req = Request(
                url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "MedMNIST64/1.0"}
            )
            with urlopen(req, timeout=90) as src:
                if src.status == 200:
                    # Some servers return the entire file in response to a Range request.
                    dest.seek(0)
                    dest.truncate()
                    shutil.copyfileobj(src, dest)
                    return
                match = re.fullmatch(
                    r"bytes (\d+)-(\d+)/(\d+)", src.headers.get("Content-Range", "")
                )
                if src.status != 206 or not match:
                    raise ValueError("Invalid response to a partial download request.")
                first, last, size = map(int, match.groups())
                if (
                    first != start
                    or last != min(end, size - 1)
                    or size <= start
                    or total not in (None, size)
                ):
                    raise ValueError("Byte range mismatch.")
                url = src.geturl()
                total = size
                shutil.copyfileobj(src, dest)
                start = dest.tell()
                if start != last + 1:
                    raise ValueError("Incomplete download chunk.")
                if start == total or start % (8 * BLOCK) == 0:
                    print(f"  {start / 2**20:.1f} / {total / 2**20:.1f} MiB", flush=True)


def download_npz(path: Path, md5: str):
    sources = [
        (
            "Kaggle",
            f"https://www.kaggle.com/api/v1/datasets/download/quyen2k6/medmnist-plus-64-shared/raw_data%2F{path.name}",
        ),
        ("Zenodo", f"https://zenodo.org/api/records/10519652/files/{path.name}/content"),
        ("Zenodo (direct)", f"https://zenodo.org/records/10519652/files/{path.name}?download=1"),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    for name, url in sources:
        print("Downloading", path.name, "from", name, flush=True)
        try:
            _transfer(url, tmp)
            if sha(tmp, "md5") != md5:
                raise ValueError("MD5 checksum does not match the official 64×64 release.")
            tmp.replace(path)
            return
        except (HTTPException, OSError, ValueError) as error:
            print(f"{name} · {error}", flush=True)
        finally:
            tmp.unlink(missing_ok=True)
    raise RuntimeError(
        f"Could not download {path.name}. Place the official file at {path} or specify --data-root."
    )
