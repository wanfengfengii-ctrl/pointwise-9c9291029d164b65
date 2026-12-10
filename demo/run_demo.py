"""Business demonstration for tagorder.

Shows, end to end:
  1. a small tape built from append + overlapping reversal records;
  2. controlled rejection of malformed rolls (bad CRC, bad reverse range);
  3. a valid artifact answering at()/count() through an independent cold
     reader, with the requested read length of a cold count() call metered.
"""

import os
import struct
import sys
import zlib

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tests"))

import tagorder
from rollutil import NaiveTape, MemoryReader, FileReader, encode_roll

ART_PATH = "/tmp/tagorder_demo_artifact.bin"
ROLL_PATH = "/tmp/tagorder_demo_roll.bin"


def section(title):
    print("\n=== %s ===" % title)


def main():
    section("1. valid tape: appends plus two overlapping run-splitting reverses")
    records = [
        (0, 7, 10),    # 7777777777
        (0, 9, 8),     # 99999999
        (0, 3, 6),     # 333333
        (1, 4, 18),    # cuts across repeated segments
        (1, 7, 22),    # overlaps the first reversal
    ]
    naive = NaiveTape()
    naive.apply(records)
    roll = encode_roll(records)
    with open(ROLL_PATH, "wb") as f:
        f.write(roll)

    parts = []
    length = tagorder.pack([roll[i:i + 37] for i in range(0, len(roll), 37)],
                           parts.append)
    with open(ART_PATH, "wb") as f:
        f.write(b"".join(parts))
    print("packed logical length:", length)
    print("tape:", "".join(str(v) for v in naive.tape))

    section("2. controlled rejection (append never called)")
    bad_crc = bytearray(roll)
    bad_crc[-1] ^= 0x01
    for name, bad in (
        ("corrupted trailing CRC", bytes(bad_crc)),
        ("reverse end beyond length",
         encode_roll([(0, 1, 5), (1, 0, 6)])),
        ("zero-count append",
         bytes(b"TO01") + bytes([0]) + struct.pack("<IQ", 1, 0)
         + bytes([255]) + struct.pack("<I",
                                      zlib.crc32(b"TO01" + bytes([0])
                                                 + struct.pack("<IQ", 1, 0)
                                                 + bytes([255])))),
    ):
        calls = []
        try:
            tagorder.pack([bad], calls.append)
        except ValueError as exc:
            print("reject %-28s -> ValueError: %s" % (name, exc))
        else:
            raise AssertionError("expected rejection for " + name)
        assert calls == []
    print("after rejection, valid roll still packs:")
    repack_parts = []
    length2 = tagorder.pack([roll], repack_parts.append)
    assert b"".join(repack_parts) == b"".join(parts)
    print("  re-pack length:", length2, "(byte-identical artifact)")

    section("3. independent cold-open query against the artifact on disk")
    reader = FileReader(ART_PATH)
    print("at(0)=%s at(11)=%s at(%d)=%s"
          % (tagorder.at(reader, 0), tagorder.at(reader, 11),
             length - 1, tagorder.at(reader, length - 1)))
    reader.reset_meter()
    c7 = tagorder.count(reader, 7, 2, 20)
    print("count(code=7, [2,20)) = %d (reference: %d), requested %d bytes"
          % (c7, naive.count(7, 2, 20), reader.requested))
    c9 = tagorder.count(reader, 9, 0, length)
    print("count(code=9, [0,%d)) = %d (reference: %d)"
          % (length, c9, naive.count(9, 0, length)))
    try:
        tagorder.count(reader, 7, 5, 4)
    except ValueError as exc:
        print("invalid interval rejected -> ValueError:", exc)
    reader.close()

    section("4. source roll removed; artifact still answers in isolation")
    os.remove(ROLL_PATH)
    reader2 = MemoryReader(open(ART_PATH, "rb").read())
    ok = all(tagorder.at(reader2, i) == naive.at(i) for i in range(length))
    print("all %d point lookups match reference after source deletion: %s"
          % (length, ok))
    assert ok
    print("\nDEMO OK")


if __name__ == "__main__":
    main()
