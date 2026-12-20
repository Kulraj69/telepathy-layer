"""The wire format: an intent becomes a checksummed frame, and back.

Frame layout (22 bytes, big endian):

    magic  4s   b"TPL1"
    seq    I    monotonic sequence number
    symbol B    0 = left hand, 1 = right hand
    conf   B    confidence in percent (0-100)
    ts_ms  Q    sender clock, milliseconds since epoch
    crc    I    CRC-32 over the 18 bytes above

A frame that fails the magic or CRC check is dropped, never guessed at: the
receiver reports a lost symbol rather than a wrong one.
"""
from __future__ import annotations

import struct
import time
import zlib
from dataclasses import dataclass

MAGIC = b"TPL1"
SYMBOLS = {0: "left", 1: "right"}
SYMBOL_CODES = {v: k for k, v in SYMBOLS.items()}
_HEADER = struct.Struct(">4sIBBQI")
_PAYLOAD = struct.Struct(">4sIBBQ")
FRAME_SIZE = _HEADER.size


class FrameError(ValueError):
    """Raised when a frame is not a valid telepathy frame."""


@dataclass(frozen=True)
class Intent:
    seq: int
    symbol: int
    confidence: float      # 0..1
    ts_ms: int

    @property
    def label(self) -> str:
        return SYMBOLS[self.symbol]

    def to_frame(self) -> bytes:
        conf = max(0, min(100, int(round(self.confidence * 100))))
        payload = _PAYLOAD.pack(MAGIC, self.seq, self.symbol, conf, self.ts_ms)
        return payload + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)

    @classmethod
    def from_frame(cls, frame: bytes) -> "Intent":
        if len(frame) != FRAME_SIZE:
            raise FrameError(f"bad frame length {len(frame)}")
        payload, crc = frame[:-4], struct.unpack(">I", frame[-4:])[0]
        if zlib.crc32(payload) & 0xFFFFFFFF != crc:
            raise FrameError("crc mismatch")
        magic, seq, symbol, conf, ts_ms = _PAYLOAD.unpack(payload)
        if magic != MAGIC:
            raise FrameError("bad magic")
        if symbol not in SYMBOLS:
            raise FrameError(f"unknown symbol {symbol}")
        if conf > 100:
            raise FrameError(f"bad confidence {conf}")
        return cls(seq=seq, symbol=symbol, confidence=conf / 100.0, ts_ms=ts_ms)


def encode(proba_left: float, seq: int, ts_ms: int | None = None) -> Intent:
    """Turn a decoder probability into a transmittable intent."""
    p_left = float(proba_left)
    symbol = 0 if p_left >= 0.5 else 1
    conf = p_left if symbol == 0 else 1.0 - p_left
    return Intent(
        seq=seq,
        symbol=symbol,
        confidence=conf,
        ts_ms=int(time.time() * 1000) if ts_ms is None else int(ts_ms),
    )


class FrameReader:
    """Incremental reader: bytes in, validated intents out, junk skipped."""

    def __init__(self):
        self.buf = bytearray()
        self.dropped = 0

    def feed(self, chunk: bytes) -> list[Intent]:
        self.buf.extend(chunk)
        out: list[Intent] = []
        while len(self.buf) >= FRAME_SIZE:
            start = self.buf.find(MAGIC)
            if start < 0:
                # keep a tail that could still be the start of a magic
                self.dropped += len(self.buf) - 3
                del self.buf[: max(0, len(self.buf) - 3)]
                return out
            if start:
                self.dropped += start
                del self.buf[:start]
            if len(self.buf) < FRAME_SIZE:
                return out
            frame = bytes(self.buf[:FRAME_SIZE])
            try:
                out.append(Intent.from_frame(frame))
            except FrameError:
                self.dropped += 1
                del self.buf[:1]      # resync one byte at a time
                continue
            del self.buf[:FRAME_SIZE]
        return out
