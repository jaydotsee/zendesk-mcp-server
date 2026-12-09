"""
Text out of non-image attachments: plain text files, and the text files inside
zip, tar.gz and gzip archives.

Archives are read in memory and never extracted to disk, so member paths
cannot escape anywhere. Every decompression is bounded: an archive built to
expand enormously (a decompression bomb) costs at most MAX_DECOMPRESSED_BYTES
of work, and any one file at most MAX_TEXT_BYTES.
"""
import codecs
import gzip
import io
import tarfile
import zipfile
import zlib
from typing import Any, Dict, IO

# The start of a long log is still useful, so text is cut off rather than
# refused. 1 MB is already far more than fits in a model's context.
MAX_TEXT_BYTES = 1024 * 1024
MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024
MAX_LISTED_FILES = 500
_SNIFF_BYTES = 8192

_ZIP_MAGIC = b'PK\x03\x04'
_GZIP_MAGIC = b'\x1f\x8b'

BINARY_HINT = "Analyse it locally instead, e.g. a pprof profile with `go tool pprof`."


def decode_text(data: bytes, truncated: bool) -> str | None:
    """The data as text if it is UTF-8 with no NUL bytes, else None."""
    if b'\x00' in data:
        return None
    try:
        # final=False keeps a multi-byte character split by a cut-off from
        # counting as invalid UTF-8.
        return codecs.getincrementaldecoder('utf-8')().decode(data, final=not truncated)
    except UnicodeDecodeError:
        return None


def is_archive(head: bytes) -> bool:
    return head.startswith((_ZIP_MAGIC, _GZIP_MAGIC))


def read_archive(content: bytes, member: str | None) -> Dict[str, Any]:
    """
    Without member: list the archive's files with their size and whether each
    is text. With member: that file's text, cut off at MAX_TEXT_BYTES.
    A gzip that is not a tar is a single file, returned as text directly.
    """
    if content.startswith(_ZIP_MAGIC):
        return _read_zip(content, member)
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(content)) as g:
            head = g.read(512)
    except (OSError, EOFError, zlib.error):
        raise ValueError("The gzip file could not be decompressed; it may be damaged.")
    if head[257:262] == b'ustar':
        return _read_tar(content, member)
    if member is not None:
        raise ValueError("This is a single gzip-compressed file, not an archive: fetch it without member.")
    with gzip.GzipFile(fileobj=io.BytesIO(content)) as g:
        return _member_text(g, "This gzip-compressed file")


def _read_zip(content: bytes, member: str | None) -> Dict[str, Any]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile:
        raise ValueError("The zip archive could not be read; it may be damaged.")
    with zf:
        if member is not None:
            try:
                info = zf.getinfo(member)
            except KeyError:
                raise ValueError(f"No file named '{member}' in the archive. Fetch it without member to list its files.")
            with zf.open(info) as f:
                return _member_text(f, f"'{member}'")
        infos = [i for i in zf.infolist() if not i.is_dir()]
        files = []
        for info in infos[:MAX_LISTED_FILES]:
            try:
                with zf.open(info) as f:
                    head = f.read(_SNIFF_BYTES)
            except (RuntimeError, NotImplementedError, zipfile.BadZipFile, zlib.error, EOFError):
                head = b'\x00'  # encrypted or unreadable: not text we can show
            files.append(_entry(info.filename, info.file_size, head))
        return {'archive': 'zip', 'files': files, 'complete': len(infos) <= MAX_LISTED_FILES}


def _read_tar(content: bytes, member: str | None) -> Dict[str, Any]:
    files = []
    complete = True
    stream = _Capped(gzip.GzipFile(fileobj=io.BytesIO(content)), MAX_DECOMPRESSED_BYTES)
    try:
        # Stream mode reads the archive once, front to back, never seeking.
        with tarfile.open(fileobj=stream, mode='r|') as tf:
            for info in tf:
                if not info.isfile():
                    continue
                if member is not None:
                    if info.name == member:
                        return _member_text(tf.extractfile(info), f"'{member}'")
                    continue
                if len(files) == MAX_LISTED_FILES:
                    complete = False
                    break
                files.append(_entry(info.name, info.size, tf.extractfile(info).read(_SNIFF_BYTES)))
    except (_TooBig, tarfile.TarError, OSError, EOFError, zlib.error):
        complete = False
    if member is not None:
        partly = "" if complete else " (only part of the archive could be read)"
        raise ValueError(f"No file named '{member}' in the archive{partly}. Fetch it without member to list its files.")
    return {'archive': 'tar.gz', 'files': files, 'complete': complete}


def _entry(name: str, size: int, head: bytes) -> Dict[str, Any]:
    return {'name': name, 'size': size, 'text': decode_text(head, truncated=True) is not None}


def _member_text(f: IO[bytes], label: str) -> Dict[str, Any]:
    data = f.read(MAX_TEXT_BYTES + 1)
    truncated = len(data) > MAX_TEXT_BYTES
    text = decode_text(data[:MAX_TEXT_BYTES], truncated)
    if text is None:
        raise ValueError(f"{label} is binary, not text, so it can't be read here. {BINARY_HINT}")
    return {'text': text, 'truncated': truncated}


class _TooBig(Exception):
    pass


class _Capped:
    """A read-only stream that raises _TooBig once more than `limit` bytes are read through it."""

    def __init__(self, f: IO[bytes], limit: int):
        self.f, self.left = f, limit

    def read(self, n: int = -1) -> bytes:
        want = self.left + 1 if n is None or n < 0 else min(n, self.left + 1)
        data = self.f.read(want)
        self.left -= len(data)
        if self.left < 0:
            raise _TooBig()
        return data
