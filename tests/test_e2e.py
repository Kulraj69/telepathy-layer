"""The two-client path over a real socket."""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from telepathy.channel import Receiver, Relay, Sender
from telepathy.codec import Intent


def test_two_clients_through_relay():
    with Relay() as relay:
        rx = Receiver(relay.host, relay.port)
        tx = Sender(relay.host, relay.port)
        truth = [Intent(seq=i, symbol=(i * 7) % 2, confidence=0.75, ts_ms=i) for i in range(25)]

        def send():
            time.sleep(0.05)
            tx.send(truth)

        threading.Thread(target=send).start()
        got = rx.recv(len(truth), timeout=5)
        assert [g.symbol for g in got] == [t.symbol for t in truth]
        assert [g.seq for g in got] == [t.seq for t in truth]
        rx.close(); tx.close()


def test_corrupted_frame_never_arrives_as_a_wrong_symbol():
    with Relay() as relay:
        rx = Receiver(relay.host, relay.port)
        tx = Sender(relay.host, relay.port)
        good = [Intent(seq=i, symbol=0, confidence=0.9, ts_ms=0).to_frame() for i in range(5)]
        bad = bytearray(good[2]); bad[5] ^= 0x08
        frames = good[:2] + [bytes(bad)] + good[3:]

        def send():
            time.sleep(0.05)
            for f in frames:
                tx.sock.sendall(f)

        threading.Thread(target=send).start()
        got = rx.recv(5, timeout=2)
        assert [g.seq for g in got] == [0, 1, 3, 4]
        rx.close(); tx.close()


@pytest.mark.skipif(not (ROOT / "data" / "cache.npz").exists(), reason="real EEG cache not built")
def test_end_to_end_on_real_eeg():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "e2e.py"), "--subject", "10"],
                         capture_output=True, text=True, cwd=str(ROOT), timeout=240)
    assert out.returncode == 0, out.stderr[-2000:]
    summary = json.loads(out.stdout)
    assert summary["frames_received"] == summary["trials"]
    assert summary["wire_accuracy"] == 1.0
    assert summary["end_to_end_accuracy"] == summary["decoder_accuracy_on_these_trials"]
