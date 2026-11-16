"""Connection to the board, used by the recorder, the live test and the game.

Two transports carry the same messages (common/protocol.py):

UDP over Wi-Fi (BoardLink), in either network setup:
- the board joins the same network as the PC (home router, phone hotspot), or
- the board hosts TTPaddle-XXXX and the PC joins it (board at 192.168.4.1).
  With board_ip="auto" (the default) the PC finds the board by sending its hello
  to 192.168.4.1 and as a broadcast on every local network, then talks only to
  the address that answered.

Bluetooth Low Energy (common/ble_link.py), for firmware built with the
t-beams3-supreme-ble environment. Pass board "ble" (first TTPaddle found) or
"ble:TTPaddle-1A2B" to open_board().

Either way the hello repeats every second so the board keeps sending to this PC.
"""
from __future__ import annotations

import socket
import threading
import time
from collections import deque

from . import protocol as P


def open_board(board: str = "auto", port: int = P.UDP_PORT, mode: int = P.MODE_KEEP):
    """BoardLink for an IP or "auto", BleBoardLink for "ble" or "ble:<name>"."""
    if board.lower() == "ble" or board.lower().startswith("ble:"):
        from .ble_link import BleBoardLink
        return BleBoardLink(board[4:] or None, mode=mode)
    return BoardLink(board, port, mode=mode)


class LinkCore:
    """Received-message state and handling shared by both transports."""

    def __init__(self, mode: int) -> None:
        self.mode = mode
        self.samples: deque = deque()          # (index, t_ms, ax..gz) for Record mode
        self.swings: deque = deque()           # (pc_time_onset_s, SwingPacket)
        self.status: P.StatusPacket | None = None
        self.last_packet_s = 0.0
        self.raw_packets = 0
        self.lost_samples = 0
        self._next_index: int | None = None
        self.clock_offset: float | None = None   # PC time minus board time (s), smallest seen = least delay
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def send(self, data: bytes) -> None:
        raise NotImplementedError

    def connected(self) -> bool:
        return time.monotonic() - self.last_packet_s < 2.0

    def wait_connected(self, timeout_s: float = 30.0) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if self.connected():
                return True
            time.sleep(0.1)
        return False

    def set_mode(self, mode: int) -> None:
        self.mode = mode
        self.send(P.hello(mode))

    def reset_counters(self) -> None:
        with self._lock:
            self.lost_samples = 0
            self.raw_packets = 0
            self._next_index = None

    def board_to_pc(self, t_ms: float) -> float:
        """Board millis() -> PC monotonic time (assumes the fastest packet had ~no delay)."""
        return t_ms / 1000.0 + (self.clock_offset or 0.0)

    def drain_samples(self) -> list:
        with self._lock:
            out = list(self.samples)
            self.samples.clear()
        return out

    def _handle(self, data: bytes, now: float) -> bool:
        """Process one message from the board. Returns False if it is not one."""
        pkt = P.parse(data)
        if pkt is None:
            return False
        self.last_packet_s = now
        if isinstance(pkt, P.RawPacket):
            if pkt.samples:
                off = now - pkt.samples[-1][0] / 1000.0
                if self.clock_offset is None or off < self.clock_offset:
                    self.clock_offset = off
                else:
                    self.clock_offset += 0.00002        # let it follow slow clock drift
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
        return True


class BoardLink(LinkCore):
    """The board over UDP (Wi-Fi)."""

    def __init__(self, board_ip: str = "auto", port: int = P.UDP_PORT, mode: int = P.MODE_KEEP):
        super().__init__(mode)
        self.port = port
        self.auto = board_ip == "auto"
        self.addr = None if self.auto else (board_ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.sock.bind(("0.0.0.0", 0))
        self.sock.settimeout(0.2)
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

    def board_address(self) -> str | None:
        return self.addr[0] if self.addr else None

    def _discovery_targets(self) -> list[str]:
        targets = {P.BOARD_IP, "255.255.255.255"}
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                ip = info[4][0]
                if not ip.startswith("127."):
                    targets.add(ip.rsplit(".", 1)[0] + ".255")   # assumes a /24 network
        except OSError:
            pass
        return sorted(targets)

    def send(self, data: bytes) -> None:
        targets = [self.addr] if self.addr else [(t, self.port) for t in self._discovery_targets()]
        for addr in targets:
            try:
                self.sock.sendto(data, addr)
            except OSError:
                pass  # network not up yet; the hello loop keeps retrying

    def _hello(self) -> None:
        while not self._stop.is_set():
            self.send(P.hello(self.mode))
            self._stop.wait(1.0)

    def _rx(self) -> None:
        while not self._stop.is_set():
            try:
                data, sender = self.sock.recvfrom(2048)
            except (socket.timeout, OSError):
                continue
            if self._handle(data, time.monotonic()) and self.addr is None:
                self.addr = (sender[0], self.port)
