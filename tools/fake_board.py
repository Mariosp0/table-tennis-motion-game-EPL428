"""Stand-in for the board on localhost, for testing the PC side without hardware.

    python -m tools.fake_board              # then use --board 127.0.0.1 elsewhere

Streams 200 Hz synthetic samples in Record mode, with a swing-shaped rotation
burst roughly every 2 s, and sends swing messages in Play/Test mode. In Play
mode, press Enter in this window to trigger a swing on demand.
"""
from __future__ import annotations

import argparse
import math
import random
import socket
import sys
import threading
import time

from common import protocol as P
from common import windowing as W


class FakeBoard:
    def __init__(self, port: int, swing_every: float, loss: float):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.setblocking(False)
        self.peer = None
        self.mode = P.MODE_RECORD
        self.swing_every = swing_every
        self.loss = loss
        self.index = 0
        self.swing_seq = 0
        self.manual = threading.Event()

    def _sample(self, t: float, burst_t: float | None, peak: float):
        ax, ay, az = random.gauss(0, 0.02), random.gauss(0, 0.02), 1 + random.gauss(0, 0.02)
        gx, gy, gz = (random.gauss(0, 3) for _ in range(3))
        if burst_t is not None and 0 <= t - burst_t < 0.25:
            ph = (t - burst_t) / 0.25
            g = peak * math.sin(math.pi * ph)
            gz += g
            gx += 0.3 * g
            ax += 6 * math.sin(2 * math.pi * ph)
        return ax, ay, az, gx, gy, gz

    def run(self) -> None:
        period = 1.0 / W.RATE_HZ
        start = time.perf_counter()
        next_t = start
        batch = []
        burst_t = None
        peak = 600.0
        next_burst = start + self.swing_every
        above = 0
        print(f"fake board on 127.0.0.1:{self.sock.getsockname()[1]}, waiting for a PC hello")
        while True:
            self._poll()
            now = time.perf_counter()
            if now < next_t:
                time.sleep(max(0.0, min(0.002, next_t - now)))
                continue
            t = next_t - start
            next_t += period
            if burst_t is None and (now >= next_burst or self.manual.is_set()):
                self.manual.clear()
                burst_t = t
                peak = random.uniform(350, 1000)
                next_burst = now + self.swing_every * random.uniform(0.8, 1.2)
            if burst_t is not None and t - burst_t > 0.6:
                burst_t = None
            s = self._sample(t, burst_t, peak)
            t_ms = int(t * 1000)
            if self.mode == P.MODE_RECORD:
                batch.append((t_ms, *s))
                if len(batch) == 10:
                    if self.peer and random.random() >= self.loss:
                        self.sock.sendto(P.encode_raw(self.index - 9, batch), self.peer)
                    batch = []
            else:
                batch = []
                mag = math.sqrt(s[3] ** 2 + s[4] ** 2 + s[5] ** 2)
                above = above + 1 if mag > W.ONSET_DPS else 0
                if above == W.ONSET_COUNT:
                    above = -W.POST_SAMPLES - W.REFRACTORY_SAMPLES
                    threading.Timer(0.3, self._send_swing, args=(min(1.0, peak / 1024),)).start()
            self.index += 1
            if self.index % W.RATE_HZ == 0 and self.peer:
                self.sock.sendto(P.encode_status(P.StatusPacket(self.mode, 87, self.index, 0, 0, self.swing_seq)),
                                 self.peer)

    def _send_swing(self, power: float) -> None:
        if not self.peer:
            return
        cls = random.randint(1, 5)
        probs = [0.02] * 6
        probs[cls] = 0.9
        pkt = P.SwingPacket(self.swing_seq, 315, cls, 0.9, power, probs)
        self.swing_seq += 1
        self.sock.sendto(P.encode_swing(pkt), self.peer)
        print(f"swing {pkt.seq}: {P.CLASS_LABELS[cls]}, power {power:.2f}")

    def _poll(self) -> None:
        try:
            data, addr = self.sock.recvfrom(256)
        except (socket.timeout, OSError):
            return
        if addr != self.peer:
            print("PC connected from", addr)
        self.peer = addr
        if data[:1] == b"H" and len(data) >= 2 and data[1] != P.MODE_KEEP and data[1] != self.mode:
            self.mode = data[1]
            print("mode ->", ["RECORD", "PLAY", "TEST"][self.mode])
        elif data[:1] == b"C" and len(data) >= 3:
            print(f"score shown on OLED: {data[1]} - {data[2]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=P.UDP_PORT)
    ap.add_argument("--swing-every", type=float, default=2.0)
    ap.add_argument("--loss", type=float, default=0.0, help="fraction of raw packets to drop")
    args = ap.parse_args()
    board = FakeBoard(args.port, args.swing_every, args.loss)

    def keys() -> None:
        for _ in sys.stdin:
            board.manual.set()

    threading.Thread(target=keys, daemon=True).start()
    try:
        board.run()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
