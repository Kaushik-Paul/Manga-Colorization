"""Safe ZIP/CBZ reading: image entries only, natural page order, size limits.

Entries are read into memory by name and never extracted with archive-supplied
paths, so ZIP-slip (`../../x`) cannot write outside our own output folders.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_ENTRY_BYTES = 64 * 1024 * 1024  # uncompressed, per page
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024  # uncompressed, whole archive
MAX_COMPRESSION_RATIO = 200  # zip-bomb guard


class ArchiveError(ValueError):
    pass


@dataclass(frozen=True)
class PageEntry:
    index: int  # 1-based position in natural order
    name: str  # path inside the archive (for report.json mapping)
    data: bytes

    @property
    def ext(self) -> str:
        return PurePosixPath(self.name).suffix.lower()

    def open(self) -> Image.Image:
        img = Image.open(io.BytesIO(self.data))
        img.load()
        return img


def natural_key(name: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _open_zip(path: Path) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ArchiveError(f"Not a ZIP/CBZ archive: {path.name}") from exc


def page_names(path: Path) -> list[str]:
    """Entry names of the image pages in natural order, without reading page data."""
    with _open_zip(path) as zf:
        return [i.filename for i in _page_infos(zf)]


def read_page(path: Path, name: str) -> bytes:
    with _open_zip(path) as zf:
        return zf.read(name)


def read_pages(path: Path) -> list[PageEntry]:
    """Return image pages from a ZIP/CBZ in natural order (1, 2, 10; folders first by path)."""
    with _open_zip(path) as zf:
        return [PageEntry(index=n, name=i.filename, data=zf.read(i)) for n, i in enumerate(_page_infos(zf), start=1)]


def _page_infos(zf: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    infos = []
    total = 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        p = PurePosixPath(info.filename)
        if p.is_absolute() or ".." in p.parts:
            continue  # unsafe path: skip (reported by callers as not-a-page)
        if p.name.startswith(".") or "__MACOSX" in p.parts or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if info.file_size > MAX_ENTRY_BYTES:
            raise ArchiveError(f"Page too large: {info.filename}")
        if info.compress_size and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO:
            raise ArchiveError(f"Suspicious compression ratio: {info.filename}")
        total += info.file_size
        if total > MAX_TOTAL_BYTES:
            raise ArchiveError("Archive too large when uncompressed")
        infos.append(info)

    infos.sort(key=lambda i: natural_key(i.filename))
    return infos
