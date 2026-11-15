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
            }
            self.ok = True
        except Exception:
            self.ok = False

    def play(self, name: str) -> None:
        if self.ok and name in self.snd:
            self.snd[name].play()
