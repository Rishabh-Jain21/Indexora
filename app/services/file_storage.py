import uuid
from pathlib import Path

import aiofiles
from fastapi import UploadFile

from app.core.config import settings


class FileStorage:
    def __init__(self, upload_dir: Path | None = None):
        self.upload_dir = upload_dir or settings.upload_dir

    async def save(self, file: UploadFile) -> tuple[str, Path, int]:
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        stored_filename = f"{uuid.uuid4()}.pdf"
        file_path = self.upload_dir / stored_filename

        file_size = 0
        max_size = settings.max_upload_size

        # Early size validation
        if file.size is not None and file.size > max_size:
            raise ValueError("File exceeds the maximum allowed size of 10 MB")

        try:
            async with aiofiles.open(file_path, "wb") as destination:
                while chunk := await file.read(1024 * 1024):
                    file_size += len(chunk)

                    if file_size > max_size:
                        raise ValueError(
                            "File exceeds the maximum allowed size of 10 MB"
                        )

                    await destination.write(chunk)

            return stored_filename, file_path, file_size

        except Exception:
            file_path.unlink(missing_ok=True)
            raise

    def delete(self, stored_filename: str) -> None:
        file_path = self.upload_dir / stored_filename
        file_path.unlink(missing_ok=True)
