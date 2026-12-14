import zipfile
from pathlib import Path

from retail_churn.data.download import extract_workbook, sha256_file


def test_extract_workbook_and_checksum(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    expected = b"workbook-placeholder"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("nested/source.xlsx", expected)

    destination = tmp_path / "raw" / "dataset.xlsx"
    extract_workbook(archive, destination)

    assert destination.read_bytes() == expected
    assert len(sha256_file(destination)) == 64

