"""Replace persistent files only after their new contents are written."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_write(path: Path, contents: bytes) -> None:
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp_path = Path(stream.name)
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
