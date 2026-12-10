"""Unit tests for tagorder: reversal semantics, chunk invariance, rejection
contract, CRC corruption and independent cold-open readers."""

import io
import os
import random
import struct
import sys
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tagorder
from rollutil import (NaiveTape, MemoryReader, FileReader, encode_roll,
                      chunkize, random_chunk_splits, pack_to_bytes, MAGIC)


class ReversalSemanticsTests(unittest.TestCase):
    def _build(self, records, sizes=None):
        roll = encode_roll(records)
        if sizes is None:
            pieces = [roll]
        else:
            pieces = chunkize(roll, sizes)
        blob, length = pack_to_bytes(pieces)
        self.assertEqual(length, len(self._naive_tape(records)))
        return blob, length

    def _naive_tape(self, records):
        t = NaiveTape()
        t.apply(records)
        return t.tape

    def test_overlapping_reverses_split_runs(self):
        # Repeated labels form long runs; two overlapping reversals each cut
        # across run boundaries (including inside a repeated segment).
        records = [
            (0, 7, 10),    # 7777777777
            (0, 9, 8),     # 99999999
            (0, 3, 6),     # 333333
            (1, 4, 18),    # cuts runs of 7 and 9 and into the 3-run
            (1, 7, 22),    # overlaps the previous reversal's range
        ]
        naive = NaiveTape()
        naive.apply(records)
        blob, length = self._build(
            records, sizes=[1, 3, 7, 13, 64, 2, 9, 128, 5])
        reader = MemoryReader(blob)
        for i in range(length + 2):
            self.assertEqual(tagorder.at(reader, i), naive.at(i),
                             "at(%d) mismatch" % i)
        for code in (3, 7, 9):
            for l in range(0, length, 3):
                for r in range(l, length + 1, 5):
                    self.assertEqual(
                        tagorder.count(reader, code, l, r),
                        naive.count(code, l, r),
                        "count(%d,%d,%d)" % (code, l, r))

    def test_random_small_tapes(self):
        rng = random.Random(1234)
        for trial in range(40):
            nrec = rng.randrange(1, 12)
            records = []
            length = 0
            for _ in range(nrec):
                if not records or rng.random() < 0.7:
                    cnt = rng.randrange(1, 15)
                    records.append((0, rng.randrange(0, 5), cnt))
                    length += cnt
                else:
                    l = rng.randrange(0, length + 1)
                    r = rng.randrange(l, length + 1)
                    records.append((1, l, r))
            naive = NaiveTape()
            naive.apply(records)
            roll = encode_roll(records)
            for sizes in ([7], [1, 2, 3], [64, 1, 17], [3, 3, 3, 3, 3]):
                blob, got_length = pack_to_bytes(chunkize(roll, sizes))
                self.assertEqual(got_length, length)
                reader = MemoryReader(blob)
                for i in range(length + 1):
                    self.assertEqual(tagorder.at(reader, i), naive.at(i))
                for code in range(6):
                    for l in (0, 1, length // 2, length):
                        for r in (l, min(length, l + 7), length):
                            self.assertEqual(
                                tagorder.count(reader, code, l, r),
                                naive.count(code, l, r))

    def test_empty_tape(self):
        roll = encode_roll([])
        blob, length = pack_to_bytes([roll])
        self.assertEqual(length, 0)
        reader = MemoryReader(blob)
        self.assertIsNone(tagorder.at(reader, 0))
        self.assertEqual(tagorder.count(reader, 1, 0, 0), 0)
        with self.assertRaises(ValueError):
            tagorder.count(reader, 1, 0, 1)


class ChunkInvarianceTests(unittest.TestCase):
    def test_same_artifact_for_different_pieces(self):
        records = [
            (0, 42, 1000),
            (0, 7, 500),
            (1, 10, 900),
            (0, 42, 300),
            (1, 0, 1800),
            (1, 333, 1777),
        ]
        roll = encode_roll(records)
        rng = random.Random(99)
        blobs = set()
        for _ in range(8):
            pieces = random_chunk_splits(roll, rng)
            blob, length = pack_to_bytes(pieces)
            blobs.add(blob)
            self.assertEqual(length, 1800)
        # Identical input record sequence => byte-identical artifact.
        self.assertEqual(len(blobs), 1)


class RejectionTests(unittest.TestCase):
    def _assert_rejected(self, pieces):
        calls = []
        with self.assertRaises(ValueError):
            tagorder.pack(iter(pieces), calls.append)
        self.assertEqual(calls, [])  # append must never fire on rejection

    def _roll_with_crc(self, body):
        data = bytearray(MAGIC)
        data += body
        data.append(255)
        crc = zlib.crc32(data) & 0xFFFFFFFF
        return bytes(data) + struct.pack("<I", crc)

    def test_bad_magic(self):
        good = encode_roll([(0, 1, 2)])
        self._assert_rejected([b"XX01" + good[4:]])
        self._assert_rejected([b"TO0"])  # short header

    def test_unknown_tag(self):
        body = bytes([2]) + struct.pack("<IQ", 1, 1)
        self._assert_rejected([self._roll_with_crc(body)])
        body = bytes([254])
        self._assert_rejected([self._roll_with_crc(body)])

    def test_zero_count_append(self):
        body = bytes([0]) + struct.pack("<IQ", 5, 0)
        self._assert_rejected([self._roll_with_crc(body)])

    def test_bad_reverse_ranges(self):
        # One valid append of length 10 first.
        prefix = bytes([0]) + struct.pack("<IQ", 5, 10)
        self._assert_rejected(
            [self._roll_with_crc(prefix + struct.pack("<BQQ", 1, 8, 7))])
        self._assert_rejected(
            [self._roll_with_crc(prefix + struct.pack("<BQQ", 1, 0, 11))])
        self._assert_rejected(
            [self._roll_with_crc(struct.pack("<BQQ", 1, 0, 1))])

    def test_length_cap(self):
        huge = MAX_LENGTH = (1 << 63) - 1
        body = bytes([0]) + struct.pack("<IQ", 1, huge)
        # Single append of exactly MAX_LENGTH is valid.
        blob, length = pack_to_bytes([self._roll_with_crc(body)])
        self.assertEqual(length, huge)
        # Two appends exceeding the cap is rejected.
        body = (bytes([0]) + struct.pack("<IQ", 1, huge)
                + bytes([0]) + struct.pack("<IQ", 1, 1))
        self._assert_rejected([self._roll_with_crc(body)])

    def test_truncation(self):
        good = encode_roll([(0, 1, 4), (1, 0, 4), (0, 2, 3)])
        for cut in range(0, len(good) - 1):
            self._assert_rejected([good[:cut]])
        # Truncation across chunk boundaries as well.
        for cut in range(0, len(good) - 1, 5):
            pieces = [good[:cut], good[cut:-1]] if cut else [good[:-1]]
            self._assert_rejected(pieces)

    def test_trailing_bytes(self):
        good = bytearray(encode_roll([(0, 1, 4)]))
        good.append(0)
        self._assert_rejected([bytes(good)])
        # Trailing byte arriving in a later chunk.
        self._assert_rejected([bytes(good[:-1]), bytes(good[-1:])])

    def test_corrupt_crc(self):
        good = bytearray(encode_roll([(0, 1, 4), (1, 1, 3)]))
        good[-1] ^= 0xFF
        self._assert_rejected([bytes(good)])
        good2 = bytearray(encode_roll([(0, 1, 4), (1, 1, 3)]))
        good2[-4] ^= 0x01  # flip a checksum byte
        self._assert_rejected([bytes(good2)])

    def test_rejection_does_not_poison_process(self):
        # After a rejection, a different, valid roll works in this process.
        with self.assertRaises(ValueError):
            tagorder.pack([b"garbage"], lambda b: None)
        records = [(0, 8, 5), (1, 1, 4)]
        blob, length = pack_to_bytes([encode_roll(records)])
        naive = NaiveTape()
        naive.apply(records)
        reader = MemoryReader(blob)
        for i in range(length):
            self.assertEqual(tagorder.at(reader, i), naive.at(i))


class ColdOpenTests(unittest.TestCase):
    def test_two_independent_readers_and_file_delete(self):
        records = [
            (0, 11, 50),
            (0, 22, 30),
            (1, 5, 60),
            (0, 11, 10),
            (1, 0, 90),
        ]
        naive = NaiveTape()
        naive.apply(records)
        roll_path = "/tmp/tagorder_roll.bin"
        art_path = "/tmp/tagorder_artifact.bin"
        with open(roll_path, "wb") as f:
            f.write(encode_roll(records))
        parts = []
        with open(roll_path, "rb") as f:
            length = tagorder.pack(iter(lambda: f.read(64), b""), parts.append)
        with open(art_path, "wb") as f:
            for p in parts:
                f.write(p)
        self.assertEqual(length, len(naive.tape))

        # Two independent cold-open readers (separate file handles).
        r1 = FileReader(art_path)
        r2 = FileReader(art_path)
        for i in range(length):
            self.assertEqual(tagorder.at(r1, i), naive.at(i))
            self.assertEqual(tagorder.at(r2, i), naive.at(i))
        for code in (11, 22):
            self.assertEqual(tagorder.count(r1, code, 0, length),
                             naive.count(code, 0, length))
            self.assertEqual(tagorder.count(r2, code, 3, length - 2),
                             naive.count(code, 3, length - 2))
        r1.close()
        r2.close()

        # Delete the source roll; queries against the artifact still work.
        os.remove(roll_path)
        r3 = FileReader(art_path)
        self.assertEqual(tagorder.at(r3, 0), naive.at(0))
        self.assertEqual(tagorder.count(r3, 22, 0, length),
                         naive.count(22, 0, length))
        r3.close()
        os.remove(art_path)


class BlockRope:
    """Independent block-list model of the tape (naive list is too slow once
    labels number in the tens of thousands)."""

    def __init__(self, block=1024):
        self.blocks = []
        self.block = block

    def append(self, code, count):
        while count:
            take = min(count, self.block - (len(self.blocks[-1])
                                            if self.blocks else 0))
            if not self.blocks or len(self.blocks[-1]) == self.block:
                self.blocks.append(bytearray())
            self.blocks[-1].extend([code] * take)
            count -= take

    def _rebuild(self, flat):
        self.blocks = [bytearray(flat[i:i + self.block])
                       for i in range(0, len(flat), self.block)]

    def reverse(self, l, r):
        # Materialize the touched span, reverse it, rebuild.
        flat = bytearray()
        for blk in self.blocks:
            flat.extend(blk)
        flat[l:r] = flat[l:r][::-1]
        self._rebuild(flat)

    def at(self, i):
        for blk in self.blocks:
            if i < len(blk):
                return blk[i]
            i -= len(blk)
        return None

    def count(self, code, l, r):
        total = 0
        pos = 0
        for blk in self.blocks:
            bs, be = pos, pos + len(blk)
            if r <= bs:
                break
            if be > l:
                total += sum(1 for v in blk[max(0, l - bs):
                                            min(len(blk), r - bs)]
                             if v == code)
            pos = be
        return total

    def __len__(self):
        return sum(len(b) for b in self.blocks)


class MediumScaleReversalTests(unittest.TestCase):
    """Reversal semantics against an independently structured oracle."""

    def test_block_rope_oracle(self):
        rng = random.Random(555)
        n_appends = 200
        base = 500
        records = []
        length = 0
        for _ in range(n_appends):
            cnt = rng.randrange(1, base)
            records.append((0, rng.randrange(0, 20), cnt))
            length += cnt
        for _ in range(150):
            l = rng.randrange(0, length + 1)
            r = rng.randrange(l, length + 1)
            records.append((1, l, r))

        oracle = BlockRope()
        for rec in records:
            if rec[0] == 0:
                oracle.append(rec[1], rec[2])
            else:
                oracle.reverse(rec[1], rec[2])
        self.assertEqual(len(oracle), length)

        blob, got = pack_to_bytes(chunkize(encode_roll(records), [37, 64, 9]))
        self.assertEqual(got, length)
        reader = MemoryReader(blob)

        for _ in range(500):
            i = rng.randrange(0, length)
            self.assertEqual(tagorder.at(reader, i), oracle.at(i))
        for _ in range(300):
            l = rng.randrange(0, length + 1)
            r = rng.randrange(l, length + 1)
            code = rng.randrange(0, 21)
            self.assertEqual(tagorder.count(reader, code, l, r),
                             oracle.count(code, l, r))


class CanonicalArtifactTests(unittest.TestCase):
    def test_same_tape_different_records_identical_artifact(self):
        # Two adjacent same-code appends vs one merged append: same tape.
        a_records = [(0, 5, 4), (0, 5, 3)]
        b_records = [(0, 5, 7)]
        blob_a, _ = pack_to_bytes([encode_roll(a_records)])
        blob_b, _ = pack_to_bytes([encode_roll(b_records)])
        self.assertEqual(blob_a, blob_b)

        # Two cancelling reversals reproduce the original tape.
        c_records = [(0, 5, 4), (0, 6, 4), (1, 0, 8), (1, 0, 8)]
        d_records = [(0, 5, 4), (0, 6, 4)]
        blob_c, _ = pack_to_bytes([encode_roll(c_records)])
        blob_d, _ = pack_to_bytes([encode_roll(d_records)])
        self.assertEqual(blob_c, blob_d)

        # And the queries obviously agree position by position.
        ra, rb = MemoryReader(blob_a), MemoryReader(blob_b)
        for i in range(7):
            self.assertEqual(tagorder.at(ra, i), tagorder.at(rb, i))
        self.assertEqual(tagorder.count(ra, 5, 0, 7),
                         tagorder.count(rb, 5, 0, 7))

    def test_artifact_corruption_detected(self):
        blob, length = pack_to_bytes([encode_roll([(0, 9, 3), (0, 1, 2)])])
        bad = bytearray(blob)
        bad[0] ^= 0xFF  # magic
        with self.assertRaises(ValueError):
            tagorder.at(MemoryReader(bytes(bad)), 0)


class QueryEdgeTests(unittest.TestCase):
    def test_single_run_and_boundary_intervals(self):
        blob, length = pack_to_bytes([encode_roll([(0, 42, 10)])])
        reader = MemoryReader(blob)
        for i in range(10):
            self.assertEqual(tagorder.at(reader, i), 42)
        self.assertEqual(tagorder.count(reader, 42, 0, 10), 10)
        self.assertEqual(tagorder.count(reader, 42, 3, 7), 4)
        self.assertEqual(tagorder.count(reader, 42, 10, 10), 0)
        self.assertEqual(tagorder.count(reader, 7, 0, 10), 0)

    def test_code_search_hits_directory_boundaries(self):
        # Codes placed so the target sits at both ends of the sorted dir.
        records = [(0, 100, 2), (0, 1, 2), (0, 250, 2), (0, 0, 2)]
        blob, length = pack_to_bytes([encode_roll(records)])
        reader = MemoryReader(blob)
        for code, expect in ((0, 2), (1, 2), (100, 2), (250, 2), (249, 0)):
            self.assertEqual(tagorder.count(reader, code, 0, length), expect)

    def test_segment_boundary_prefix_counts(self):
        # Reverse so code 5 ends up in two separated segments.
        records = [(0, 5, 4), (0, 6, 4), (0, 5, 2), (1, 2, 8)]
        naive = NaiveTape()
        naive.apply(records)
        blob, length = pack_to_bytes([encode_roll(records)])
        reader = MemoryReader(blob)
        for l in range(length + 1):
            for r in range(l, length + 1):
                self.assertEqual(tagorder.count(reader, 5, l, r),
                                 naive.count(5, l, r))


class QueryValidationTests(unittest.TestCase):
    def setUp(self):
        self.records = [(0, 5, 10), (1, 2, 8)]
        self.blob, self.length = pack_to_bytes(
            [encode_roll(self.records)])
        self.reader = MemoryReader(self.blob)

    def test_invalid_intervals(self):
        with self.assertRaises(ValueError):
            tagorder.count(self.reader, 5, -1, 5)
        with self.assertRaises(ValueError):
            tagorder.count(self.reader, 5, 3, 2)
        with self.assertRaises(ValueError):
            tagorder.count(self.reader, 5, 0, self.length + 1)
        with self.assertRaises(ValueError):
            tagorder.count(self.reader, 5, 9, self.length + 1)

    def test_at_out_of_range(self):
        self.assertIsNone(tagorder.at(self.reader, -1))
        self.assertIsNone(tagorder.at(self.reader, self.length))
        self.assertIsNone(tagorder.at(self.reader, 10 ** 12))

    def test_absent_code(self):
        self.assertEqual(tagorder.count(self.reader, 999, 0, self.length), 0)
        self.assertEqual(tagorder.count(self.reader, 0, 0, 0), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
