"""Shared helpers for tagorder tests: source-roll encoding, chunking,
naive tape simulation and independent artifact readers."""

import os
import random
import struct
import zlib

MAGIC = b"TO01"


def encode_roll(records):
    """Encode (tag, ...) record tuples into a valid source roll, with CRC."""
    buf = bytearray(MAGIC)
    for rec in records:
        tag = rec[0]
        buf.append(tag)
        if tag == 0:
            _, code, count = rec
            buf += struct.pack("<IQ", code, count)
        elif tag == 1:
            _, l, r = rec
            buf += struct.pack("<QQ", l, r)
        else:
            raise ValueError("bad test tag")
    buf.append(255)
    crc = zlib.crc32(buf) & 0xFFFFFFFF
    buf += struct.pack("<I", crc)
    return bytes(buf)


def chunkize(data, sizes):
    """Split data into pieces with the given (cyclic) non-empty sizes."""
    out = []
    i = 0
    k = 0
    while i < len(data):
        s = sizes[k % len(sizes)]
        k += 1
        out.append(data[i:i + s])
        i += s
    return out


def random_chunk_splits(data, rng, max_piece=65536):
    out = []
    i = 0
    while i < len(data):
        s = rng.randrange(1, max_piece + 1)
        out.append(data[i:i + s])
        i += s
    return out


class NaiveTape:
    """Plain-list reference semantics for small tapes."""

    def __init__(self):
        self.tape = []

    def apply(self, records):
        for rec in records:
            if rec[0] == 0:
                _, code, count = rec
                self.tape.extend([code] * count)
            elif rec[0] == 1:
                _, l, r = rec
                self.tape[l:r] = reversed(self.tape[l:r])

    def at(self, i):
        if 0 <= i < len(self.tape):
            return self.tape[i]
        return None

    def count(self, code, l, r):
        return sum(1 for v in self.tape[l:r] if v == code)


class MemoryReader:
    """Independent in-memory read(offset, length) callback with metering."""

    def __init__(self, blob):
        self._blob = bytes(blob)
        self.requested = 0
        self.calls = 0

    def __call__(self, offset, length):
        if length < 0 or offset < 0 or offset + length > len(self._blob):
            raise ValueError("read outside artifact")
        self.requested += length
        self.calls += 1
        return self._blob[offset:offset + length]

    def reset_meter(self):
        self.requested = 0
        self.calls = 0


class FileReader:
    """Independent file-backed cold-open reader with per-call metering."""

    def __init__(self, path):
        self._f = open(path, "rb")
        self.requested = 0
        self.calls = 0

    def __call__(self, offset, length):
        if length < 0 or offset < 0:
            raise ValueError("bad read arguments")
        self._f.seek(offset)
        data = self._f.read(length)
        if len(data) != length:
            raise ValueError("short artifact read")
        self.requested += length
        self.calls += 1
        return data

    def reset_meter(self):
        self.requested = 0
        self.calls = 0

    def close(self):
        self._f.close()


def pack_to_bytes(roll_pieces):
    parts = []
    import tagorder
    length = tagorder.pack(roll_pieces, parts.append)
    return b"".join(parts), length
