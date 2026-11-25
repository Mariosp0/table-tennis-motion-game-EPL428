"""Small synthesised sound effects (no audio files needed)."""
from __future__ import annotations

import numpy as np
import pygame

RATE = 44100


def _tone(freq: float, ms: float, decay: float, vol: float, noise: float = 0.0, sweep: float = 0.0):
    t = np.arange(int(RATE * ms / 1000)) / RATE
    f = freq * (1 + sweep * t)
    wave = np.sin(2 * np.pi * f * t) * np.exp(-t * decay)
    if noise:
        wave += noise * np.random.default_rng(0).standard_normal(len(t)) * np.exp(-t * decay * 2)
    wave = np.clip(wave * vol, -1, 1)
    data = (wave * 32767).astype(np.int16)
    return np.column_stack([data, data])


def _crowd(ms: float, vol: float, claps: int, seed: int):
    """A crowd cheer: smoothed noise that swells and fades, with scattered claps."""
    rng = np.random.default_rng(seed)
    n = int(RATE * ms / 1000)
    t = np.arange(n) / RATE
    noise = rng.standard_normal(n)
    k = 24                                                   # moving average = a soft, roar-like low pass
    roar = np.convolve(noise, np.ones(k) / k, mode="same") * 3.0
    env = np.minimum(1.0, t / 0.18) * np.exp(-np.maximum(0.0, t - 0.25) * 1.6)
    wave = roar * env
    for _ in range(claps):                                   # claps: very short noise bursts
        start = int(rng.uniform(0.05, 0.85) * n)
        length = int(RATE * 0.012)
        end = min(n, start + length)
        wave[start:end] += rng.standard_normal(end - start) * np.exp(-np.arange(end - start) / (length / 4)) * 0.5
    wave = np.clip(wave * vol, -1, 1)
    data = (wave * 32767).astype(np.int16)
    return np.column_stack([data, data])


class Sounds:
    def __init__(self, enabled: bool = True) -> None:
        self.ok = False
        if not enabled:
            return
        try:
            pygame.mixer.init(RATE, -16, 2, 256)
            mk = pygame.sndarray.make_sound
            self.snd = {
                "bounce": mk(_tone(1900, 45, 90, 0.35, 0.15)),
                "hit": mk(_tone(950, 60, 60, 0.55, 0.35)),
                "net": mk(_tone(220, 120, 25, 0.4, 0.2)),
                "point": mk(np.concatenate([_tone(660, 110, 12, 0.3), _tone(880, 180, 10, 0.3)])),
                "miss": mk(_tone(300, 220, 10, 0.3, sweep=-1.5)),
                "over": mk(np.concatenate([_tone(523, 140, 8, 0.3), _tone(659, 140, 8, 0.3), _tone(784, 300, 6, 0.3)])),
                "cheer": mk(_crowd(1400, 0.22, 25, 1)),
                "cheer_big": mk(_crowd(2600, 0.32, 90, 2)),
            }
            self.ok = True
        except Exception:
            self.ok = False

    def play(self, name: str, volume: float = 1.0) -> None:
        if self.ok and name in self.snd:
            ch = self.snd[name].play()
            if ch is not None:
                ch.set_volume(max(0.0, min(1.0, volume)))
