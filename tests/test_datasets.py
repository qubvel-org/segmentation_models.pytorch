import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from segmentation_models_pytorch.datasets.oxford_pet import (
    download_url,
    extract_archive,
)

CONTENT = b"oxford pet"
SHA256 = hashlib.sha256(CONTENT).hexdigest()


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "source" / "data.bin"
    path.parent.mkdir()
    path.write_bytes(CONTENT)
    return path


def test_download_url(source: Path, tmp_path: Path) -> None:
    filepath = tmp_path / "out" / "data.bin"
    download_url(source.as_uri(), str(filepath), sha256=SHA256)
    assert filepath.read_bytes() == CONTENT
    assert not Path(str(filepath) + ".part").exists()


def test_download_url_checksum_mismatch(source: Path, tmp_path: Path) -> None:
    source.write_bytes(b"tampered")
    filepath = tmp_path / "out" / "data.bin"
    for _ in range(2):  # a failed download must not be accepted on the next call
        with pytest.raises(RuntimeError, match="Checksum mismatch"):
            download_url(source.as_uri(), str(filepath), sha256=SHA256)
        assert not filepath.exists()
        assert not Path(str(filepath) + ".part").exists()


def test_download_url_existing_file_valid(tmp_path: Path) -> None:
    filepath = tmp_path / "data.bin"
    filepath.write_bytes(CONTENT)
    missing = (tmp_path / "missing.bin").as_uri()  # would fail if downloaded
    download_url(missing, str(filepath), sha256=SHA256)
    assert filepath.read_bytes() == CONTENT


def test_download_url_existing_file_invalid(source: Path, tmp_path: Path) -> None:
    filepath = tmp_path / "data.bin"
    filepath.write_bytes(b"partial")
    download_url(source.as_uri(), str(filepath), sha256=SHA256)
    assert filepath.read_bytes() == CONTENT


def test_download_url_existing_file_no_checksum(tmp_path: Path) -> None:
    filepath = tmp_path / "data.bin"
    filepath.write_bytes(b"anything")
    missing = (tmp_path / "missing.bin").as_uri()
    download_url(missing, str(filepath))
    assert filepath.read_bytes() == b"anything"


def test_extract_archive(tmp_path: Path) -> None:
    archive = tmp_path / "images.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("images/a.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))

    extract_archive(str(archive))
    extracted = tmp_path / "images" / "a.txt"
    assert extracted.read_bytes() == b"x"

    # an archive that was already extracted is not extracted again
    extracted.write_bytes(b"edited")
    extract_archive(str(archive))
    assert extracted.read_bytes() == b"edited"
