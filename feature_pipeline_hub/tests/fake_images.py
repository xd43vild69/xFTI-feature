"""Tiny but valid image files for tests of what leaves the machine.

The packager parses every image to strip its metadata and refuses one it cannot parse, so a
dataset of placeholder bytes is no longer packable. These are real files, built by hand (no
Pillow), and each can carry a marker in a metadata block, which is how a test proves that
metadata does not travel: the marker must be gone after packaging, the pixels must not.
"""

from __future__ import annotations

import struct
import zlib


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png_bytes(pixel: bytes = b"\x10\x20\x30", *, metadata: bytes = b"") -> bytes:
    """A 1x1 RGB PNG. `metadata` goes into a tEXt chunk, which must not survive packaging."""
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    parts = [b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", ihdr)]
    if metadata:
        parts.append(_png_chunk(b"tEXt", b"Comment\x00" + metadata))
    parts += [_png_chunk(b"IDAT", zlib.compress(b"\x00" + pixel)), _png_chunk(b"IEND", b"")]
    return b"".join(parts)
