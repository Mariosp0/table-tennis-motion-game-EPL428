"""Two-step live-paddle calibration (menu: C, with the board).

1. Hold the paddle still in your ready pose, face towards the screen: gravity
   then lies along the handle, which gives the handle axis in the sensor frame.
2. Push the paddle once, straight towards the screen: the start of the push
   accelerates along the face normal, which gives the face direction (the mean
   of its first 30 ms; a push that goes clearly up or down is asked again).

Both are fixed by how the board is taped to the paddle, so this is done once;
the result is saved in data/paddle_calib.json (see motion.MotionTracker).
"""
from __future__ import annotations

HOLD_S = 1.2
PUSH_TIMEOUT_S = 6.0
DONE_S = 2.5


class Calibration:
    def __init__(self, tracker) -> None:
        self.tr = tracker
        self.step = "hold"          # hold | push | done
        self.msg = ""
        self.t = 0.0
        self._handle = None

    def update(self, dt: float) -> bool:
        """Advance; True when finished (the game returns to the menu)."""
        self.t += dt
        if self.step == "hold":
            if self.tr.still_seconds() >= HOLD_S:
                self._handle = self.tr.acc_still
                self.tr.arm_push()
                self.step, self.t, self.msg = "push", 0.0, ""
        elif self.step == "push":
            if self.tr.push_vec is not None:
                if self.tr.push_too_steep():
                    self.step, self.t = "hold", 0.0
                    self.msg = "That push went up or down. Push level, straight towards the screen."
                elif self.tr.set_calibration(self._handle, self.tr.push_vec):
                    self.step, self.t = "done", 0.0
                else:
                    self.step, self.t = "hold", 0.0
                    self.msg = "That push went along the handle. Push the face towards the screen."
            elif self.t > PUSH_TIMEOUT_S:
                self.step, self.t, self.msg = "hold", 0.0, "No push seen. Let's try again."
        elif self.step == "done" and self.t > DONE_S:
            return True
        return False

    def hold_progress(self) -> float:
        return min(1.0, self.tr.still_seconds() / HOLD_S) if self.step == "hold" else 1.0
