"""
Reading text out of archives, without HTTP: the attachments module works on bytes.
"""
import gzip
import io
import tarfile
import zipfile

import pytest

from zendesk_mcp_server import attachments

PPROF_LIKE = b"\x0a\x13\x00\x01\x02\x03binary profile"


def make_zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def make_tar_gz(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        dir_info = tarfile.TarInfo("bundle")
        dir_info.type = tarfile.DIRTYPE
        tf.addfile(dir_info)
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


BUNDLE = {
    "bundle/gateway.log": b"level=error msg=boom\n",
    "bundle/tyk.conf": b'{"listen_port": 8080}',
    "bundle/cpu.pprof": PPROF_LIKE,
}


@pytest.mark.parametrize("make,kind", [(make_zip, "zip"), (make_tar_gz, "tar.gz")])
def test_listing_marks_which_files_are_text(make, kind):
    result = attachments.read_archive(make(BUNDLE), member=None)

    assert result["archive"] == kind
    assert result["complete"] is True
    assert result["files"] == [
        {"name": "bundle/gateway.log", "size": 21, "text": True},
        {"name": "bundle/tyk.conf", "size": 21, "text": True},
        {"name": "bundle/cpu.pprof", "size": len(PPROF_LIKE), "text": False},
    ], "directories are left out"


@pytest.mark.parametrize("make", [make_zip, make_tar_gz])
def test_member_is_read_as_text(make):
    result = attachments.read_archive(make(BUNDLE), member="bundle/gateway.log")

    assert result == {"text": "level=error msg=boom\n", "truncated": False}


@pytest.mark.parametrize("make", [make_zip, make_tar_gz])
def test_binary_member_is_refused_with_a_pprof_hint(make):
    with pytest.raises(ValueError, match="binary.*go tool pprof"):
        attachments.read_archive(make(BUNDLE), member="bundle/cpu.pprof")


@pytest.mark.parametrize("make", [make_zip, make_tar_gz])
def test_missing_member_says_how_to_list(make):
    with pytest.raises(ValueError, match="No file named 'nope'.*without member"):
        attachments.read_archive(make(BUNDLE), member="nope")


@pytest.mark.parametrize("make", [make_zip, make_tar_gz])
def test_long_member_is_cut_off(make, monkeypatch):
    monkeypatch.setattr(attachments, "MAX_TEXT_BYTES", 5)

    result = attachments.read_archive(make(BUNDLE), member="bundle/gateway.log")

    assert result == {"text": "level", "truncated": True}


def test_single_gzipped_log_comes_back_as_text():
    assert attachments.read_archive(gzip.compress(b"line one\nline two\n"), member=None) == {
        "text": "line one\nline two\n", "truncated": False,
    }


def test_gzipped_pprof_profile_is_refused():
    with pytest.raises(ValueError, match="binary.*go tool pprof"):
        attachments.read_archive(gzip.compress(PPROF_LIKE), member=None)


def test_member_on_a_single_gzip_is_refused():
    with pytest.raises(ValueError, match="single gzip-compressed file"):
        attachments.read_archive(gzip.compress(b"log"), member="x")


def test_decompression_bomb_stops_at_the_cap(monkeypatch):
    """A tar.gz that expands far past the cap is listed only as far as the cap, not decompressed in full."""
    monkeypatch.setattr(attachments, "MAX_DECOMPRESSED_BYTES", 64 * 1024)
    bomb = make_tar_gz({"a.log": b"x" * 10_000, "huge.bin": b"\x00" * 5_000_000, "z.log": b"after"})

    result = attachments.read_archive(bomb, member=None)

    assert result["complete"] is False
    assert [f["name"] for f in result["files"]] == ["a.log", "huge.bin"]


def test_zip_member_read_is_bounded():
    """A zip member that expands hugely is only decompressed as far as the text cap."""
    bomb = make_zip({"huge.log": b"a" * 50_000_000})

    result = attachments.read_archive(bomb, member="huge.log")

    assert result["truncated"] is True
    assert len(result["text"]) == attachments.MAX_TEXT_BYTES


def test_listing_is_capped(monkeypatch):
    monkeypatch.setattr(attachments, "MAX_LISTED_FILES", 2)

    result = attachments.read_archive(make_zip(BUNDLE), member=None)

    assert len(result["files"]) == 2
    assert result["complete"] is False


@pytest.mark.parametrize("body", [b"PK\x03\x04 truncated zip", b"\x1f\x8b\x08 truncated gzip"])
def test_damaged_archives_are_refused(body):
    with pytest.raises(ValueError, match="could not be"):
        attachments.read_archive(body, member=None)
