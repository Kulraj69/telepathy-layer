import pytest

from telepathy.codec import FRAME_SIZE, FrameError, FrameReader, Intent, encode


def test_roundtrip():
    intent = Intent(seq=7, symbol=1, confidence=0.83, ts_ms=1_700_000_000_000)
    frame = intent.to_frame()
    assert len(frame) == FRAME_SIZE == 22
    assert Intent.from_frame(frame) == intent


def test_encode_picks_side_and_confidence():
    left = encode(0.9, seq=0)
    right = encode(0.2, seq=1)
    assert left.symbol == 0 and left.confidence == pytest.approx(0.9)
    assert right.symbol == 1 and right.confidence == pytest.approx(0.8)


def test_single_bit_flip_is_rejected():
    frame = bytearray(encode(0.9, seq=3, ts_ms=123).to_frame())
    frame[6] ^= 0x01
    with pytest.raises(FrameError):
        Intent.from_frame(bytes(frame))


def test_bad_magic_is_rejected():
    frame = b"XXXX" + encode(0.9, seq=1, ts_ms=1).to_frame()[4:]
    with pytest.raises(FrameError):
        Intent.from_frame(frame)


def test_reader_resyncs_after_junk():
    good = [encode(p, seq=i, ts_ms=1000 + i).to_frame() for i, p in enumerate([0.9, 0.1, 0.7])]
    stream = b"\x00\x01garbage" + good[0] + b"\xff\xff" + good[1] + good[2]
    reader = FrameReader()
    out = reader.feed(stream)
    assert [i.seq for i in out] == [0, 1, 2]
    assert reader.dropped > 0


def test_reader_handles_split_chunks():
    frame = encode(0.6, seq=9, ts_ms=5).to_frame()
    reader = FrameReader()
    assert reader.feed(frame[:5]) == []
    assert [i.seq for i in reader.feed(frame[5:])] == [9]
