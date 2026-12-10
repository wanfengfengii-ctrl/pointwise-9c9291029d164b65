"""Full-load driver for tagorder.

Scenario fixed by the task:
  * 240000 append records, 1000000 labels each, code = record index % 251;
  * after appends, 2000 reversals; seed 821, two positions drawn per reversal
    and ordered into a half-open interval;
  * cold queries continue the *same* RNG stream: 400 pairs of positions plus
    a code each; whole-tape and empty intervals are checked separately.

Budgets asserted here:
  * pack single-process CPU <= 24 s (measured without instrumentation);
  * extra Python allocation peak <= 48 MiB (measured in a separate
    tracemalloc subprocess, since tracemalloc itself slows execution ~5x);
  * artifact <= 64 MiB;
  * total requested read length of any one cold count() <= 96 KiB, measured
    by the independent read callback.
"""

import os
import random
import struct
import subprocess
import sys
import time
import zlib

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tests"))

import tagorder
from rollutil import MemoryReader, FileReader

N_APPENDS = 240000
RUN_LABELS = 1000000
N_REVERSES = 2000
N_QUERIES = 400
SEED = 821
CHUNK = 64 * 1024
MAX_PACK_SECONDS = 24.0
MAX_PEAK_MIB = 48.0
MAX_ARTIFACT_MIB = 64.0
MAX_COLD_READ_KIB = 96.0
MAX_LENGTH = (1 << 63) - 1
ART_PATH = "/tmp/tagorder_full_artifact.bin"
ROLL_PATH = "/tmp/tagorder_full_roll.bin"


def build_roll_and_rng():
    rng = random.Random(SEED)
    length = N_APPENDS * RUN_LABELS
    data = bytearray(b"TO01")
    for idx in range(N_APPENDS):
        data += bytes([0]) + struct.pack("<IQ", idx % 251, RUN_LABELS)
    for _ in range(N_REVERSES):
        a = rng.randrange(0, length)
        b = rng.randrange(0, length)
        if a > b:
            a, b = b, a
        data += bytes([1]) + struct.pack("<QQ", a, b)
    data.append(255)
    data += struct.pack("<I", zlib.crc32(data) & 0xFFFFFFFF)
    return bytes(data), rng, length


def chunk_stream(data, chunk=CHUNK):
    for i in range(0, len(data), chunk):
        yield data[i:i + chunk]


def memory_subprocess():
    """Re-pack under tracemalloc; print only the library allocation peak."""
    import tracemalloc
    roll, _, _ = build_roll_and_rng()
    sink = open(os.devnull, "wb")
    tracemalloc.start()
    tagorder.pack(chunk_stream(roll), sink.write)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    sink.close()
    print("PEAK_BYTES=%d" % peak)


def main():
    mem_only = "--mem-only" in sys.argv
    if mem_only:
        memory_subprocess()
        return

    assert N_APPENDS * RUN_LABELS <= MAX_LENGTH
    roll, rng, length = build_roll_and_rng()
    with open(ROLL_PATH, "wb") as f:
        f.write(roll)
    print("source roll: %.2f MiB" % (len(roll) / 2 ** 20))

    # The append sink writes straight to disk: caller-owned buffer, not
    # charged to the library's extra Python allocations.
    art_file = open(ART_PATH, "wb")
    t0 = time.perf_counter()
    got_length = tagorder.pack(chunk_stream(roll), art_file.write)
    pack_seconds = time.perf_counter() - t0
    art_file.close()
    assert got_length == length

    artifact_size = os.path.getsize(ART_PATH)
    art_mib = artifact_size / 2 ** 20
    print("pack: %.2fs (budget %.0fs), artifact %.2f MiB (budget %.0f)"
          % (pack_seconds, MAX_PACK_SECONDS, art_mib, MAX_ARTIFACT_MIB))
    assert pack_seconds <= MAX_PACK_SECONDS, pack_seconds
    assert art_mib <= MAX_ARTIFACT_MIB, art_mib

    # Separate tracemalloc subprocess for the allocation peak.
    proc = subprocess.run(
        [sys.executable, "-B", os.path.abspath(__file__), "--mem-only"],
        capture_output=True, text=True, cwd=_ROOT)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise AssertionError("memory subprocess failed")
    peak = int(proc.stdout.strip().split("=")[1])
    peak_mib = peak / 2 ** 20
    print("extra python peak: %.2f MiB (budget %.0f)"
          % (peak_mib, MAX_PEAK_MIB))
    assert peak_mib <= MAX_PEAK_MIB, peak_mib

    # Independent cold-open readers (one memory, one file-backed).
    reader = MemoryReader(open(ART_PATH, "rb").read())
    file_reader = FileReader(ART_PATH)

    # --- 400 cold queries continuing the same RNG stream -------------------
    worst = 0
    for _ in range(N_QUERIES):
        a = rng.randrange(0, length + 1)
        b = rng.randrange(0, length + 1)
        if a > b:
            a, b = b, a
        code = rng.randrange(0, 251)
        reader.reset_meter()
        v = tagorder.count(reader, code, a, b)
        worst = max(worst, reader.requested)
        if a == b:
            assert v == 0
        assert 0 <= v <= (b - a)

    # Whole-tape totals are reversal invariants: every appended run of code c
    # survives any sequence of reversals with the same multiplicity.
    totals = {}
    for code in (0, 1, 125, 250):
        reader.reset_meter()
        totals[code] = tagorder.count(reader, code, 0, length)
        worst = max(worst, reader.requested)
        expect = sum(RUN_LABELS for idx in range(N_APPENDS)
                     if idx % 251 == code)
        assert totals[code] == expect, (code, totals[code], expect)
        assert tagorder.count(reader, code, 777, 777) == 0
        # The independent file-based cold reader returns the same answer.
        assert tagorder.count(file_reader, code, 0, length) == expect

    # at() and count() consistency: the label found at i has count 1 on [i,i+1).
    rng2 = random.Random(SEED + 1)
    for _ in range(300):
        i = rng2.randrange(0, length)
        code = tagorder.at(reader, i)
        assert 0 <= code <= 250
        assert tagorder.count(reader, code, i, i + 1) == 1

    # Out-of-range and invalid interval behavior under the cold reader.
    assert tagorder.at(reader, length) is None
    assert tagorder.at(reader, -1) is None
    for bad in ((-1, 1), (0, length + 1), (5, 4)):
        try:
            tagorder.count(reader, 0, bad[0], bad[1])
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for %r" % (bad,))

    cold_kib = worst / 1024
    print("worst cold count() read total: %.2f KiB (budget %.0f)"
          % (cold_kib, MAX_COLD_READ_KIB))
    assert cold_kib <= MAX_COLD_READ_KIB, cold_kib
    print("whole-tape totals sample:", {k: totals[k] for k in sorted(totals)})

    # Delete the source roll; the artifact keeps answering on its own.
    os.remove(ROLL_PATH)
    assert tagorder.at(file_reader, 0) is not None
    file_reader.close()
    print("ALL FULL-LOAD CHECKS PASSED")
    print("artifact kept at %s (%.2f MiB)" % (ART_PATH, art_mib))


if __name__ == "__main__":
    main()
