"""UDP message layouts shared with the firmware (firmware/src/protocol.h).

All little-endian and packed. Keep both files in step.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

BOARD_IP = "192.168.4.1"
UDP_PORT = 4210

ACC_LSB_PER_G = 2048.0
GYRO_LSB_PER_DPS = 32.0

MODE_RECORD, MODE_PLAY, MODE_TEST = 0, 1, 2
MODE_KEEP = 255
NO_MODEL = 255

CLASSES = ["none", "forehand_drive", "backhand_drive", "forehand_topspin", "backhand_slice", "smash"]
CLASS_LABELS = ["None", "Forehand drive", "Backhand drive", "Forehand topspin", "Backhand slice", "Smash"]

_RAW_HDR = struct.Struct("<cBHI")        # type, count, reserved, first_index
_RAW_SAMPLE = struct.Struct("<I6h")      # t_ms, ax ay az gx gy gz (fixed point)
_SWING = struct.Struct("<cIHBBB6B")      # 16 bytes
_STATUS = struct.Struct("<cBbBIIII")     # 20 bytes
_HELLO = struct.Struct("<cB")
_LABEL = struct.Struct("<cBBB")
_SCORE = struct.Struct("<cBBB")
_TEST = struct.Struct("<cBHH")

assert _SWING.size == 16 and _STATUS.size == 20 and _RAW_SAMPLE.size == 16


@dataclass
class RawPacket:
    first_index: int
    samples: list[tuple[int, float, float, float, float, float, float]]  # t_ms + g + dps


@dataclass
class SwingPacket:
    seq: int
    age_ms: int
    cls: int
    confidence: float
    power: float
    probs: list[float]


@dataclass
class StatusPacket:
    mode: int
    battery: int
    sample_index: int
    read_failures: int
    queue_drops: int
    swings: int


def parse(data: bytes):
    """Return a RawPacket, SwingPacket or StatusPacket, or None for anything else."""
    if not data:
        return None
    kind = data[:1]
    if kind == b"R" and len(data) >= _RAW_HDR.size:
        _, count, _, first = _RAW_HDR.unpack_from(data)
        if len(data) < _RAW_HDR.size + count * _RAW_SAMPLE.size:
            return None
        samples = []
        for i in range(count):
            t, ax, ay, az, gx, gy, gz = _RAW_SAMPLE.unpack_from(data, _RAW_HDR.size + i * _RAW_SAMPLE.size)
            samples.append((t, ax / ACC_LSB_PER_G, ay / ACC_LSB_PER_G, az / ACC_LSB_PER_G,
                            gx / GYRO_LSB_PER_DPS, gy / GYRO_LSB_PER_DPS, gz / GYRO_LSB_PER_DPS))
        return RawPacket(first, samples)
    if kind == b"S" and len(data) >= _SWING.size:
        _, seq, age, cls, conf, power, *probs = _SWING.unpack_from(data)
        return SwingPacket(seq, age, cls, conf / 255, power / 255, [p / 255 for p in probs])
    if kind == b"B" and len(data) >= _STATUS.size:
        _, mode, batt, _, idx, fails, drops, swings = _STATUS.unpack_from(data)
        return StatusPacket(mode, batt, idx, fails, drops, swings)
    return None


# ---- PC -> board ------------------------------------------------------------
def hello(mode: int = MODE_KEEP) -> bytes:
    return _HELLO.pack(b"H", mode)


def label(session: int, cls: int, set_no: int) -> bytes:
    return _LABEL.pack(b"L", session, cls, set_no)


def score(you: int, opp: int, game_over: bool = False) -> bytes:
    return _SCORE.pack(b"C", you, opp, 1 if game_over else 0)


def test_prompt(expected: int, correct: int, total: int) -> bytes:
    return _TEST.pack(b"T", expected, correct, total)


# ---- Encoders, used by tools/fake_board.py -----------------------------------
def _fx(v: float, lsb: float) -> int:
    return max(-32768, min(32767, round(v * lsb)))


def encode_raw(first_index: int, samples) -> bytes:
    out = bytearray(_RAW_HDR.pack(b"R", len(samples), 0, first_index))
    for t, ax, ay, az, gx, gy, gz in samples:
        out += _RAW_SAMPLE.pack(int(t) & 0xFFFFFFFF,
                                _fx(ax, ACC_LSB_PER_G), _fx(ay, ACC_LSB_PER_G), _fx(az, ACC_LSB_PER_G),
                                _fx(gx, GYRO_LSB_PER_DPS), _fx(gy, GYRO_LSB_PER_DPS), _fx(gz, GYRO_LSB_PER_DPS))
    return bytes(out)


def encode_swing(p: SwingPacket) -> bytes:
    return _SWING.pack(b"S", p.seq, min(p.age_ms, 65535), p.cls, round(p.confidence * 255),
                       round(p.power * 255), *[round(x * 255) for x in p.probs])


def encode_status(p: StatusPacket) -> bytes:
    return _STATUS.pack(b"B", p.mode, p.battery, 0, p.sample_index, p.read_failures, p.queue_drops, p.swings)
