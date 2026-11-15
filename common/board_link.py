"""UDP connection to the board, used by the recorder, the live test and the game.

The board hosts the Wi-Fi network. Join it from the PC, then this class sends
a hello every second so the board knows where to send its packets.
"""
from __future__ import annotations

import socket
import threading
import time
from collections import deque

from . import protocol as P


class BoardLink:
    def __init__(self, board_ip: str = P.BOARD_IP, port: int = P.UDP_PORT, mode: int = P.MODE_KEEP):
        self.addr = (board_ip, port)
        self.mode = mode
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", 0))
        self.sock.settimeout(0.2)
        self.samples: deque = deque()          # (index, t_ms, ax..gz) for Record mode
        self.swings: deque = deque()           # (pc_time_onset_s, SwingPacket)
        self.status: P.StatusPacket | None = None
        self.last_packet_s = 0.0
        self.raw_packets = 0
        self.lost_samples = 0
        self._next_index: int | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=self._rx, daemon=True),
                         threading.Thread(target=self._hello, daemon=True)]

    def start(self) -> "BoardLink":
        for t in self._threads:
            t.start()
        return self

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1)
        self.sock.close()

    def connected(self) -> bool:
        return time.monotonic() - self.last_packet_s < 2.0

    def wait_connected(self, timeout_s: float = 30.0) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if self.connected():
                return True
            time.sleep(0.1)
        return False

    def send(self, data: bytes) -> None:
        try:
            self.sock.sendto(data, self.addr)
        except OSError:
            pass  # network not up yet; the hello loop keeps retrying

    def set_mode(self, mode: int) -> None:
        self.mode = mode
        self.send(P.hello(mode))

    def reset_counters(self) -> None:
        with self._lock:
            self.lost_samples = 0
            self.raw_packets = 0
            self._next_index = None

    def drain_samples(self) -> list:
        with self._lock:
            out = list(self.samples)
            self.samples.clear()
        return out

    def _hello(self) -> None:
        while not self._stop.is_set():
            self.send(P.hello(self.mode))
            self._stop.wait(1.0)

    def _rx(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self.sock.recvfrom(2048)
            except (socket.timeout, OSError):
                continue
            now = time.monotonic()
            pkt = P.parse(data)
            if pkt is None:
                continue
            self.last_packet_s = now
            if isinstance(pkt, P.RawPacket):
                with self._lock:
                    if self._next_index is not None and pkt.first_index > self._next_index:
                        self.lost_samples += pkt.first_index - self._next_index
                    self._next_index = pkt.first_index + len(pkt.samples)
                    self.raw_packets += 1
                    for i, s in enumerate(pkt.samples):
                        self.samples.append((pkt.first_index + i, *s))
            elif isinstance(pkt, P.SwingPacket):
                # Place the onset on the PC clock: arrival minus the board's age.
                self.swings.append((now - pkt.age_ms / 1000.0, pkt))
            elif isinstance(pkt, P.StatusPacket):
                self.status = pkt
