"""Download the robot model and the walking policy from the Open Duck project.

Neither is part of this repository: they belong to their authors. Every file is pinned to one
commit and checked against a SHA-256 hash, so everybody measures exactly the same robot.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

RAW_URL = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"


def cache_dir() -> Path:
    """Where the downloaded files live. Override with the YETSADUCK_CACHE variable."""
    default = Path.home() / ".cache" / "yetsaduck"
    return Path(os.environ.get("YETSADUCK_CACHE", default))


def _manifest() -> dict:
    return json.loads(resources.files("yetsaduck").joinpath("upstream.json").read_text())


def _is_valid(path: Path, sha256: str) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256


def _download(url: str, target: Path, sha256: str) -> None:
    with urllib.request.urlopen(url, timeout=60) as response:
        content = response.read()
    found = hashlib.sha256(content).hexdigest()
    if found != sha256:
        raise RuntimeError(f"Checksum mismatch for {url}\n  expected {sha256}\n  found    {found}")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Write next to the target and rename, so an interrupted download never looks complete.
    partial = target.with_name(f"{target.name}.{os.getpid()}.part")
    partial.write_bytes(content)
    partial.replace(target)


def _ensure(section: str) -> Path:
    """Make sure all files of one manifest section are present and unchanged."""
    entry = _manifest()[section]
    folder = cache_dir() / section / entry["commit"][:12]
    missing = [
        (name, sha256)
        for name, sha256 in entry["files"].items()
        if not _is_valid(folder / name, sha256)
    ]
    if missing:
        print(f"Downloading {len(missing)} file(s) from github.com/{entry['repo']} ...", flush=True)

        def fetch(item: tuple[str, str]) -> None:
            name, sha256 = item
            path = f"{entry['root']}/{name}".lstrip("/")
            url = RAW_URL.format(repo=entry["repo"], commit=entry["commit"], path=path)
            _download(url, folder / name, sha256)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, missing))
    return folder


def robot_scene() -> Path:
    """Path of the original flat-ground scene of Open Duck Mini v2."""
    return _ensure("robot") / "scene_flat_terrain.xml"


def policy_file() -> Path:
    """Path of the pre-trained walking policy (ONNX)."""
    return _ensure("policy") / "BEST_WALK_ONNX_2.onnx"
