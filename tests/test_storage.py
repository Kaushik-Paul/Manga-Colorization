from datetime import timedelta
from urllib.parse import unquote

import pytest

from main.storage import (
    Layout,
    LocalStorage,
    StorageError,
    check_file_name,
    colored_name,
    content_disposition,
    read_json,
    write_json,
)

ODD_NAMES = [
    "[Urakan] Tomo Mama Ijiri - Playing With Yuuko Mama [English].zip",
    "(C99) [Circle (Author)] Title! #1 ~Extra~ (Eng) {Group}.cbz",
    "日本語のタイトル 第1話.cbz",
    "Ünïcødé & 'quotes' \"double\".zip",
    "[Studio] 日本語 — A’s & B 100%20.zip",
    "[Studio] 日本語 — A’s & B 100%20.cbz",
]


@pytest.mark.parametrize("name", ODD_NAMES)
def test_file_names_are_kept_exactly(name, tmp_path):
    layout = Layout("colorization")
    key = layout.raw("job1", name)
    assert key == f"colorization/raw/job1/{name}"

    storage = LocalStorage(tmp_path)
    src = tmp_path / "src.bin"
    src.write_bytes(b"data")
    storage.upload_file(key, src)
    assert storage.list("colorization/raw/job1/") == [key]
    out = tmp_path / "out" / "x.bin"
    storage.download_file(key, out)
    assert out.read_bytes() == b"data"


@pytest.mark.parametrize("bad", ["", "..", "a/b.zip", "a\\b.zip", "a\nb.zip", "x" * 600])
def test_unsafe_names_rejected(bad):
    with pytest.raises(StorageError):
        check_file_name(bad)


@pytest.mark.parametrize("name", ODD_NAMES)
def test_content_disposition_round_trips_utf8_name(name):
    header = content_disposition(name)
    assert header.startswith('attachment; filename="')
    encoded = header.split("filename*=UTF-8''", 1)[1]
    assert unquote(encoded) == name
    fallback = header.split('filename="', 1)[1].split('";', 1)[0]
    assert all(32 <= ord(c) < 127 for c in fallback) and '"' not in fallback


def test_brackets_survive_in_ascii_fallback():
    name = ODD_NAMES[0]
    assert f'filename="{name}"' in content_disposition(name)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("[Group] Title v01.cbz", "[Group] Title v01 (colored).cbz"),
        ("漫画 第1話.zip", "漫画 第1話 (colored).zip"),
        ("Vol.2 Ch.10.cbz", "Vol.2 Ch.10 (colored).cbz"),
        ("archive", "archive (colored)"),
        (".cbz", ".cbz (colored)"),
        ("Title (colored).cbz", "Title (colored).cbz"),
        ("[Studio] 日本語 — A’s & B 100%20.zip", "[Studio] 日本語 — A’s & B 100%20 (colored).zip"),
        ("[Studio] 日本語 — A’s & B 100%20.cbz", "[Studio] 日本語 — A’s & B 100%20 (colored).cbz"),
    ],
)
def test_colored_name(name, expected):
    assert colored_name(name) == expected


def test_json_and_prefix_ops(tmp_path):
    storage = LocalStorage(tmp_path)
    layout = Layout("colorization")
    write_json(storage, layout.job("j1"), {"name": ODD_NAMES[2]})
    assert read_json(storage, layout.job("j1")) == {"name": ODD_NAMES[2]}
    assert read_json(storage, layout.job("missing")) is None
    storage.write_bytes(layout.chunk("j1", 3), b"zip")
    assert storage.list(layout.chunks("j1")) == ["colorization/jobs/j1/chunks/00003.zip"]
    assert storage.size(layout.chunk("j1", 3)) == 3
    assert storage.delete(layout.chunk("j1", 3)) is True
    assert storage.delete(layout.chunk("j1", 3)) is False
    assert sum(storage.delete_prefix(p) for p in layout.job_prefixes("j1")) == 1
    assert storage.list("colorization/") == []


def test_local_storage_blocks_escaping_keys(tmp_path):
    storage = LocalStorage(tmp_path / "root")
    with pytest.raises(StorageError):
        storage.write_bytes("../outside.txt", b"x")


def test_local_download_url(tmp_path):
    storage = LocalStorage(tmp_path)
    storage.write_bytes("colorization/colored/j/a.zip", b"x")
    assert storage.download_url("colorization/colored/j/a.zip", "a.zip", timedelta(hours=1)).startswith("file://")
