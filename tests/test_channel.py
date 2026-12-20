import threading
import time

from telepathy.channel import LossyChannel, Receiver, Relay, Sender
from telepathy.codec import Intent


def test_relay_forwards_in_order():
    with Relay() as relay:
        rx = Receiver(relay.host, relay.port)
        tx = Sender(relay.host, relay.port)
        intents = [Intent(seq=i, symbol=i % 2, confidence=0.9, ts_ms=0) for i in range(10)]

        def send():
            time.sleep(0.05)
            tx.send(intents)

        threading.Thread(target=send).start()
        got = rx.recv(10, timeout=5)
        assert [g.seq for g in got] == list(range(10))
        assert relay.bytes_forwarded == 22 * 10
        rx.close(); tx.close()


def test_lossy_channel_drops_and_corrupts():
    frames = [Intent(i, 0, 0.9, 0).to_frame() for i in range(200)]
    ch = LossyChannel(drop_prob=0.5, bitflip_prob=0.5, seed=1)
    out = ch.apply(frames)
    assert 0 < len(out) < len(frames)
    assert any(a != b for a, b in zip(out, frames))
