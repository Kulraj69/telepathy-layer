"""The link itself: a TCP relay plus the two ends of a conversation.

Two clients connect to the relay and announce themselves; the relay forwards every
byte the sender writes to every receiver. Nothing about the payload is interpreted
in the middle: the relay only moves frames.
"""
from __future__ import annotations

import socket
import socketserver
import threading
import time

from .codec import FRAME_SIZE, FrameReader, Intent

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 47811


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        relay: "Relay" = self.server.relay  # type: ignore[attr-defined]
        conn = self.request
        conn.settimeout(None)
        role = b""
        while not role.endswith(b"\n"):
            chunk = conn.recv(1)
            if not chunk:
                return
            role += chunk
        role = role.strip().upper()
        if role == b"SENDER":
            relay._add_sender(conn)
        elif role == b"RECEIVER":
            relay._add_receiver(conn)
        else:
            conn.close()
            return
        try:
            while True:
                data = conn.recv(4096)
                if not data:
                    break
                if role == b"SENDER":
                    relay._fanout(data)
        finally:
            relay._remove(conn)


class Relay:
    """Threaded relay server. Use as a context manager."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = 0):
        self._senders: list[socket.socket] = []
        self._receivers: list[socket.socket] = []
        self._lock = threading.Lock()
        self.bytes_forwarded = 0
        self._server = socketserver.ThreadingTCPServer((host, port), _Handler)
        self._server.daemon_threads = True
        self._server.allow_reuse_address = True
        self._server.relay = self  # type: ignore[attr-defined]
        self.host, self.port = self._server.server_address[:2]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _add_sender(self, conn):
        with self._lock:
            self._senders.append(conn)

    def _add_receiver(self, conn):
        with self._lock:
            self._receivers.append(conn)

    def _remove(self, conn):
        with self._lock:
            for lst in (self._senders, self._receivers):
                if conn in lst:
                    lst.remove(conn)
        try:
            conn.close()
        except OSError:
            pass

    def _fanout(self, data: bytes):
        with self._lock:
            targets = list(self._receivers)
        self.bytes_forwarded += len(data)
        for sock in targets:
            try:
                sock.sendall(data)
            except OSError:
                self._remove(sock)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        for conn in self._senders + self._receivers:
            try:
                conn.close()
            except OSError:
                pass
        return False


def _connect(host, port, role, retries=50, delay=0.1) -> socket.socket:
    last = None
    for _ in range(retries):
        try:
            sock = socket.create_connection((host, port), timeout=5)
            sock.sendall(role.encode() + b"\n")
            sock.settimeout(30)
            return sock
        except OSError as exc:  # relay may still be starting
            last = exc
            time.sleep(delay)
    raise ConnectionError(f"could not reach relay at {host}:{port}: {last}")


class Sender:
    def __init__(self, host=DEFAULT_HOST, port=DEFAULT_PORT):
        self.sock = _connect(host, port, "SENDER")

    def send(self, intents):
        for intent in intents:
            self.sock.sendall(intent.to_frame())

    def close(self):
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class Receiver:
    def __init__(self, host=DEFAULT_HOST, port=DEFAULT_PORT):
        self.sock = _connect(host, port, "RECEIVER")
        self.reader = FrameReader()
        self.buf = b""

    def recv(self, n: int, timeout: float = 10.0) -> list[Intent]:
        """Read until n intents have arrived (or the timeout expires)."""
        deadline = time.time() + timeout
        out: list[Intent] = []
        while len(out) < n and time.time() < deadline:
            self.sock.settimeout(max(0.05, deadline - time.time()))
            try:
                chunk = self.sock.recv(4096)
            except socket.timeout:
                break
            if not chunk:
                break
            out.extend(self.reader.feed(chunk))
        return out

    def close(self):
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class LossyChannel:
    """A deliberately bad link: drops whole frames or flips single bits.

    Used to show what the CRC is for. The socket path is unchanged.
    """

    def __init__(self, drop_prob=0.0, bitflip_prob=0.0, seed=0):
        import random

        self.drop_prob = drop_prob
        self.bitflip_prob = bitflip_prob
        self.rng = random.Random(seed)

    def apply(self, frames: list[bytes]) -> list[bytes]:
        out = []
        for frame in frames:
            if self.rng.random() < self.drop_prob:
                continue
            if self.rng.random() < self.bitflip_prob:
                i = self.rng.randrange(len(frame))
                b = bytearray(frame)
                b[i] ^= 1 << self.rng.randrange(8)
                frame = bytes(b)
            out.append(frame)
        return out
