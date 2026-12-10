"""tagorder - single-pass label-tape roll packer and read-only query library.

A source roll describes a tape of 4-byte labels as append records (tag 0)
and in-place reversal records (tag 1), terminated by tag 255 plus a
CRC-32 checksum.  See the project README for the full wire format.

:func:`pack` parses the roll exactly once, validates it, and emits a
self-contained artifact through an ``append`` callback.  The artifact keeps
enough data to answer :func:`at` / :func:`count` on its own; the source roll
may be deleted afterwards and queries may run in a different process.
"""

import struct
import sys
import zlib
from array import array

__all__ = ["pack", "at", "count"]

# ---------------------------------------------------------------------------
# Source roll constants
# ---------------------------------------------------------------------------
SRC_MAGIC = b"TO01"
TAG_APPEND = 0
TAG_REVERSE = 1
TAG_END = 255
MAX_LENGTH = (1 << 63) - 1

# ---------------------------------------------------------------------------
# Artifact format (little endian), fully self contained:
#
#   header     64 bytes (struct below, zero padded)
#   runs       run_count * 20 bytes  <QQI>  (start, end, code), tape order
#   directory  dir_count * 16 bytes  <IQI>  (code, segment_offset, seg_count)
#   segments   seg_count * 24 bytes  <QQQ>  (start, end, prefix_before)
#
# The runs table backs point lookups (binary search by position).  Every
# distinct code owns one contiguous segment table holding the runs that
# carry that code, in tape order, with the running count of the code before
# each segment.  Prefix counts turn count(l, r) into two binary searches,
# each touching only O(log n) bytes of the artifact.
# ---------------------------------------------------------------------------
ART_MAGIC = b"TG01"
ART_VERSION = 1
HEADER_SIZE = 64
RUN_SIZE = 20
DIR_SIZE = 16
SEG_SIZE = 24
FLUSH_SIZE = 1 << 16

_HEADER = struct.Struct("<4sIIQIIQQQ")  # 52 bytes, zero padded to 64
_RUN = struct.Struct("<QQI")
_DIR = struct.Struct("<IQI")
_SEG = struct.Struct("<QQQ")

# Treap recursion depth is O(log n); raise the interpreter limit defensively.
sys.setrecursionlimit(max(sys.getrecursionlimit(), 100000))


def _reject(msg):
    raise ValueError("invalid source roll: " + msg)


# ---------------------------------------------------------------------------
# Implicit treap of runs with lazy reversal.
# Each node is one run: label ``code`` repeated ``runlen`` times.  Subtree
# size counts physical labels, so splits are by label index.  All node data
# lives in compact ``array`` storage instead of Python objects.
# ---------------------------------------------------------------------------
class _Treap:
    __slots__ = ("left", "right", "prio", "code", "size", "runlen", "rev",
                 "root", "total", "_rng")

    def __init__(self):
        self.left = array("i", [0])
        self.right = array("i", [0])
        self.prio = array("I", [0])
        self.code = array("I", [0])
        self.size = array("q", [0])
        self.runlen = array("q", [0])
        self.rev = bytearray([0])
        self.root = 0
        self.total = 0
        # xorshift32: deterministic, independent of record chunking.
        self._rng = 0x12345678

    def _next_prio(self):
        x = self._rng
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        x &= 0xFFFFFFFF
        self._rng = x
        return x if x else 1

    def _node(self, code, length):
        idx = len(self.size)
        self.left.append(0)
        self.right.append(0)
        self.prio.append(self._next_prio())
        self.code.append(code)
        self.runlen.append(length)
        self.size.append(length)
        self.rev.append(0)
        return idx

    def _upd(self, t):
        self.size[t] = (self.size[self.left[t]]
                        + self.runlen[t]
                        + self.size[self.right[t]])

    def _push(self, t):
        if self.rev[t]:
            l = self.left[t]
            r = self.right[t]
            self.left[t] = r
            self.right[t] = l
            if l:
                self.rev[l] ^= 1
            if r:
                self.rev[r] ^= 1
            self.rev[t] = 0

    def _split(self, t, k):
        """Split subtree t into labels [0, k) and [k, size(t))."""
        if t == 0:
            return 0, 0
        self._push(t)
        left = self.left[t]
        ls = self.size[left]
        rl = self.runlen[t]
        if k <= ls:
            a, b = self._split(left, k)
            self.left[t] = b
            self._upd(t)
            return a, t
        if k >= ls + rl:
            a, b = self._split(self.right[t], k - ls - rl)
            self.right[t] = a
            self._upd(t)
            return t, b
        # Cut inside this run: keep the left part in t, mint a right twin.
        left_len = k - ls
        right_len = rl - left_len
        r = self.right[t]
        self.runlen[t] = left_len
        self.right[t] = 0
        self._upd(t)
        twin = self._node(self.code[t], right_len)
        self.right[twin] = r
        self._upd(twin)
        return t, twin

    def _merge(self, a, b):
        # Hot path: bind arrays locally and inline push/upd to avoid the
        # per-call method overhead that dominates append-heavy workloads.
        if a == 0:
            return b
        if b == 0:
            return a
        left = self.left
        right = self.right
        prio = self.prio
        size = self.size
        rl = self.runlen
        rev = self.rev
        merge = self._merge
        if rev[a]:
            la, ra = left[a], right[a]
            left[a], right[a] = ra, la
            if la:
                rev[la] ^= 1
            if ra:
                rev[ra] ^= 1
            rev[a] = 0
        if rev[b]:
            lb, rb = left[b], right[b]
            left[b], right[b] = rb, lb
            if lb:
                rev[lb] ^= 1
            if rb:
                rev[rb] ^= 1
            rev[b] = 0
        if prio[a] > prio[b]:
            right[a] = merge(right[a], b)
            size[a] = size[left[a]] + rl[a] + size[right[a]]
            return a
        left[b] = merge(a, left[b])
        size[b] = size[left[b]] + rl[b] + size[right[b]]
        return b

    def append_run(self, code, count):
        node = self._node(code, count)
        self.root = self._merge(self.root, node)
        self.total += count

    def reverse(self, l, r):
        a, rest = self._split(self.root, l)
        mid, c = self._split(rest, r - l)
        if mid:
            self.rev[mid] ^= 1
        self.root = self._merge(self._merge(a, mid), c)

    def to_run_arrays(self):
        """Iterative in-order walk; returns (starts, ends, codes, length)."""
        starts = array("q")
        ends = array("q")
        codes = array("I")
        stack = []
        t = self.root
        pos = 0
        left = self.left
        right = self.right
        rl = self.runlen
        cc = self.code
        while t or stack:
            while t:
                self._push(t)
                stack.append(t)
                t = left[t]
            t = stack.pop()
            start = pos
            pos += rl[t]
            starts.append(start)
            ends.append(pos)
            codes.append(cc[t])
            t = right[t]
        return starts, ends, codes, pos


# Parser states.
_ST_MAGIC = -1
_ST_TAG = 0
_ST_APP_CODE = 1
_ST_APP_COUNT = 2
_ST_REV_L = 3
_ST_REV_R = 4
_ST_END_CRC = 5


def pack(chunks, append):
    """Validate a source roll and emit its query artifact.

    ``chunks`` is an iterable of non-empty bytes-like pieces (each at most
    64 KiB by contract); piece boundaries never affect the result.
    ``append(blob)`` is only called after the whole roll has been read and
    validated, and is never called on a rejected roll.

    Returns the final logical tape length (number of physical labels).
    Raises ValueError for every malformed roll described by the contract.
    """
    treap = _Treap()
    buf = bytearray()
    pos = 0
    crc = 0
    crc_pos = 0  # crc covers buf[:crc_pos] of the *current* buffer
    state = _ST_MAGIC
    magic_seen = 0
    ended = False
    code = 0
    rev_l = 0

    def fold_crc():
        # One CRC update per compacted window instead of one per field.
        nonlocal crc, crc_pos
        if pos > crc_pos:
            crc = zlib.crc32(buf[crc_pos:pos], crc)
            crc_pos = pos

    def compact():
        nonlocal pos, crc_pos
        if pos >= 8192:
            fold_crc()
            del buf[:pos]
            pos = 0
            crc_pos = 0

    for chunk in chunks:
        if ended:
            _reject("trailing bytes after end marker")
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            _reject("chunk is not bytes-like")
        buf.extend(chunk)
        compact()

        while True:
            avail = len(buf) - pos

            if state == _ST_MAGIC:
                if avail < 4 - magic_seen:
                    break
                take = 4 - magic_seen
                if bytes(buf[pos:pos + take]) != SRC_MAGIC[
                        magic_seen:magic_seen + take]:
                    _reject("bad or missing roll header")
                pos += take
                magic_seen += take
                if magic_seen == 4:
                    state = _ST_TAG
                continue

            if state == _ST_TAG:
                if avail < 1:
                    break
                tag = buf[pos]
                pos += 1
                if tag == TAG_APPEND:
                    state = _ST_APP_CODE
                elif tag == TAG_REVERSE:
                    state = _ST_REV_L
                elif tag == TAG_END:
                    state = _ST_END_CRC
                else:
                    _reject("unknown record tag %d" % tag)
                continue

            if state == _ST_APP_CODE:
                if avail < 4:
                    break
                code = struct.unpack_from("<I", buf, pos)[0]
                pos += 4
                state = _ST_APP_COUNT
                continue

            if state == _ST_APP_COUNT:
                if avail < 8:
                    break
                count = struct.unpack_from("<Q", buf, pos)[0]
                pos += 8
                if count == 0:
                    _reject("zero-count append")
                if treap.total + count > MAX_LENGTH:
                    _reject("tape exceeds maximum logical length")
                treap.append_run(code, count)
                state = _ST_TAG
                continue

            if state == _ST_REV_L:
                if avail < 8:
                    break
                rev_l = struct.unpack_from("<Q", buf, pos)[0]
                pos += 8
                state = _ST_REV_R
                continue

            if state == _ST_REV_R:
                if avail < 8:
                    break
                rev_r = struct.unpack_from("<Q", buf, pos)[0]
                pos += 8
                if rev_r < rev_l:
                    _reject("reverse end before start")
                if rev_r > treap.total:
                    _reject("reverse end beyond current tape length")
                if rev_l < rev_r:
                    treap.reverse(rev_l, rev_r)
                state = _ST_TAG
                continue

            # state == _ST_END_CRC: fold everything through the end tag,
            # then read the four checksum bytes (excluded from the CRC).
            if avail < 4:
                break
            fold_crc()
            stored_crc = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            if pos != len(buf):
                _reject("trailing bytes after end marker")
            if (crc & 0xFFFFFFFF) != stored_crc:
                _reject("CRC-32 mismatch")
            ended = True
            break

        compact()

    if not ended:
        _reject("truncated roll or missing end marker")

    return _emit(treap, append)


def _emit(treap, append):
    """Flatten the treap and write the self-contained artifact."""
    raw_starts, raw_ends, raw_codes, length = treap.to_run_arrays()
    del treap

    # Coalesce adjacent runs of the same code so the artifact is a canonical
    # function of the final tape: different record sequences yielding the
    # same tape produce byte-identical artifacts and identical query answers.
    starts = array("q")
    ends = array("q")
    codes = array("I")
    for i in range(len(raw_codes)):
        c = raw_codes[i]
        if codes and codes[-1] == c and ends[-1] == raw_starts[i]:
            # Adjacent same-code run: extend the previous run's end.
            ends[-1] = raw_ends[i]
            continue
        starts.append(raw_starts[i])
        ends.append(raw_ends[i])
        codes.append(c)
    del raw_starts, raw_ends, raw_codes
    run_count = len(codes)

    # Per-code flattened (start, end, prefix_before) triples in tape order.
    segments = {}
    prefix = {}
    for i in range(run_count):
        c = codes[i]
        arr = segments.get(c)
        if arr is None:
            arr = array("q")
            segments[c] = arr
            prefix[c] = 0
        arr.append(starts[i])
        arr.append(ends[i])
        arr.append(prefix[c])
        prefix[c] += ends[i] - starts[i]
    del prefix

    ordered_codes = sorted(segments)
    dir_count = len(ordered_codes)
    runs_off = HEADER_SIZE
    dir_off = runs_off + RUN_SIZE * run_count
    seg_base = dir_off + DIR_SIZE * dir_count

    seg_off = seg_base
    directory = []
    for c in ordered_codes:
        arr = segments[c]
        directory.append((c, seg_off, len(arr) // 3))
        seg_off += len(arr) * 8
    file_size = seg_off

    header = bytearray(HEADER_SIZE)
    _HEADER.pack_into(header, 0, ART_MAGIC, ART_VERSION, 0, length,
                      run_count, dir_count, runs_off, dir_off, file_size)
    append(bytes(header))

    # Runs table, flushed in bounded batches.
    out = bytearray()
    for i in range(run_count):
        out += _RUN.pack(starts[i], ends[i], codes[i])
        if len(out) >= FLUSH_SIZE:
            append(bytes(out))
            out.clear()
    if out:
        append(bytes(out))
        out.clear()
    del starts, ends, codes

    # Code directory.
    for c, off, cnt in directory:
        out += _DIR.pack(c, off, cnt)
        if len(out) >= FLUSH_SIZE:
            append(bytes(out))
            out.clear()

    # Per-code segment tables.
    for c in ordered_codes:
        arr = segments[c]
        for j in range(0, len(arr), 3):
            out += _SEG.pack(arr[j], arr[j + 1], arr[j + 2])
            if len(out) >= FLUSH_SIZE:
                append(bytes(out))
                out.clear()
    if out:
        append(bytes(out))

    return length


# ---------------------------------------------------------------------------
# Read side: every query is a handful of small independent read() calls.
# ---------------------------------------------------------------------------
def _read_exact(read, offset, length):
    data = read(offset, length)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("artifact read returned non-bytes data")
    if len(data) != length:
        raise ValueError("artifact read returned insufficient data")
    return data


def _read_header(read):
    data = _read_exact(read, 0, HEADER_SIZE)
    (magic, version, flags, length, run_count, dir_count,
     runs_off, dir_off, file_size) = _HEADER.unpack_from(data, 0)
    if magic != ART_MAGIC or version != ART_VERSION or flags != 0:
        raise ValueError("unrecognized artifact header")
    if runs_off != HEADER_SIZE:
        raise ValueError("corrupt artifact layout")
    if not (dir_off == runs_off + RUN_SIZE * run_count
            and file_size >= dir_off + DIR_SIZE * dir_count):
        raise ValueError("corrupt artifact layout")
    return length, run_count, dir_count, runs_off, dir_off, file_size


def at(read, i):
    """Return the label at position ``i`` (0-based), or None if out of range."""
    if not isinstance(i, int) or isinstance(i, bool):
        raise TypeError("position must be an integer")
    length, run_count, _, runs_off, _, _ = _read_header(read)
    if i < 0 or i >= length:
        return None
    if run_count == 0:
        return None
    # Rightmost run whose start <= i.
    lo, hi = 0, run_count
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        start = struct.unpack_from(
            "<Q", _read_exact(read, runs_off + mid * RUN_SIZE, 8), 0)[0]
        if start <= i:
            lo = mid
        else:
            hi = mid
    s, e, code = _RUN.unpack(
        _read_exact(read, runs_off + lo * RUN_SIZE, RUN_SIZE))
    if s <= i < e:
        return code
    return None


def _prefix(read, seg_off, seg_count, x):
    """Count of one code on [0, x); uses only that code's segment table."""
    if x <= 0 or seg_count == 0:
        return 0
    # Number of segments with start < x (segments are ordered and disjoint).
    lo, hi = 0, seg_count
    while lo < hi:
        mid = (lo + hi) // 2
        start = struct.unpack_from(
            "<Q", _read_exact(read, seg_off + mid * SEG_SIZE, 8), 0)[0]
        if start < x:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        return 0
    s, e, before = _SEG.unpack(
        _read_exact(read, seg_off + (lo - 1) * SEG_SIZE, SEG_SIZE))
    if x >= e:
        return before + (e - s)
    return before + (x - s)


def count(read, code, l, r):
    """Count occurrences of ``code`` in the half-open interval [l, r)."""
    for name, value in (("code", code), ("l", l), ("r", r)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("%s must be an integer" % name)
    if code < 0 or code > 0xFFFFFFFF:
        raise ValueError("code out of unsigned 32-bit range")
    length, _, dir_count, _, dir_off, _ = _read_header(read)
    if l < 0 or r < l or r > length:
        raise ValueError("invalid interval [%d, %d)" % (l, r))
    if l == r:
        return 0
    if dir_count == 0:
        return 0
    # Locate the directory entry for code (directory is sorted by code).
    lo, hi = 0, dir_count
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        dc = struct.unpack_from(
            "<I", _read_exact(read, dir_off + mid * DIR_SIZE, 4), 0)[0]
        if dc <= code:
            lo = mid
        else:
            hi = mid
    found_code, seg_off, seg_count = _DIR.unpack(
        _read_exact(read, dir_off + lo * DIR_SIZE, DIR_SIZE))
    if found_code != code:
        return 0
    return (_prefix(read, seg_off, seg_count, r)
            - _prefix(read, seg_off, seg_count, l))
