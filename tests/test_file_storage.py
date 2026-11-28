from io import BytesIO

import pytest
from fastapi import UploadFile

from app.services.file_storage import FileStorage


@pytest.mark.asyncio
async def test_save_file(tmp_path):
    storage = FileStorage(upload_dir=tmp_path)

    file = UploadFile(
        filename="sample.pdf",
        file=BytesIO(b"%PDF- sample content"),
        headers={"content-type": "application/pdf"},
    )

    stored_filename, file_path, file_size = await storage.save(file)

    assert file_path.exists()
    assert file_path.name == stored_filename
    assert file_size == len(b"%PDF- sample content")


def test_delete_file(tmp_path):
    storage = FileStorage(upload_dir=tmp_path)

    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"sample")

    storage.delete("sample.pdf")

    assert not file_path.exists()


def test_delete_missing_file(tmp_path):
    storage = FileStorage(upload_dir=tmp_path)

    # Should not raise an exception
    storage.delete("missing.pdf")
