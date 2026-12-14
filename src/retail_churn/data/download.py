"""Download and safely extract the UCI Online Retail II workbook."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import yaml

from retail_churn.utils.paths import PROJECT_ROOT, project_path


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a SHA-256 checksum for a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, force: bool = False) -> Path:
    """Download a URL atomically to ``destination``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        return destination

    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "retail-churn-research/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination


def extract_workbook(archive: Path, destination: Path, force: bool = False) -> Path:
    """Extract the single workbook from the UCI archive without unsafe paths."""
    if destination.exists() and not force:
        return destination

    with zipfile.ZipFile(archive) as zipped:
        workbook_members = [
            info
            for info in zipped.infolist()
            if not info.is_dir() and Path(info.filename).suffix.lower() in {".xlsx", ".xls"}
        ]
        if len(workbook_members) != 1:
            names = [member.filename for member in workbook_members]
            raise ValueError(f"Expected one workbook in archive, found {names}")

        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipped.open(workbook_members[0]) as source, destination.open("wb") as output:
            shutil.copyfileobj(source, output)
    return destination


def acquire_dataset(config_path: Path | None = None, force: bool = False) -> dict[str, str]:
    """Download, extract, and checksum the configured dataset."""
    config_path = config_path or PROJECT_ROOT / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    archive = project_path(config["paths"]["archive"])
    workbook = project_path(config["paths"]["workbook"])

    download_file(config["source"]["url"], archive, force=force)
    extract_workbook(archive, workbook, force=force)
    return {
        "archive": str(archive),
        "archive_sha256": sha256_file(archive),
        "workbook": str(workbook),
        "workbook_sha256": sha256_file(workbook),
    }

