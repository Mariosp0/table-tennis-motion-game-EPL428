"""Bridges the match and the animation: builds each player's AnimInput every frame,
runs the animators (game/anim.py) and stores the skeletons on the match (m.skel)
and in its replay history, so renderers and replays show the same poses.
"""
from __future__ import annotations

from dataclasses import replace

from . import physics as ph
from .match import LEAD_S, Match
from .skeleton import AnimInput

PLAYER_BASE_Y = -0.62
BOT_BASE_Y = ph.TABLE_L + 0.62
FACE_OFFSET = ph.BALL_R + 0.004      # the blade centre sits this far behind the ball, so the ball
                                     # rests on the rubber face instead of inside the blade


def _on_face(pos, side: str):
    """Where the blade centre goes to meet a ball at pos (the ball comes along y)."""
    if pos is None:
        return None
    x, y, z = pos
    return (x, y - FACE_OFFSET, z) if side == "player" else (x, y + FACE_OFFSET, z)


class Choreographer:
    def __init__(self, m: Match) -> None:
        from .anim import Animator
        self.m = m
        self.anim = {"player": Animator("player", m.hand_sign), "bot": Animator("bot", 1.0)}

    def _mode(self, side: str) -> str:
        m = self.m
        if m.state in ("point", "over") and m.last_point_winner:
            return "point_won" if m.last_point_winner == side else "point_lost"
        if m.state == "serve" and m.server == side:
            plan = m.plans.get(side)
            return "rally" if plan is not None and plan.kind == "serve" else "serve_wait"
        return "rally"

    def _contact(self, side: str, now: float):
        m = self.m
        if side == "player":
            if m.pending is not None:
                return m.pending.contact_time, _on_face(m.held_pos(now), side)
            if m.predicted is not None and m.state == "rally":
                cb = m.predicted[1]
                return m.predicted[0] + LEAD_S, _on_face((cb.x, cb.y, cb.z), side)
            return None
        plan = m.plans.get("bot")
        return (plan.contact_time, _on_face(plan.contact_pos, side)) if plan is not None else None

    @staticmethod
    def _plan(plan, side: str):
        if plan is None:
            return None
        return replace(plan, contact_pos=_on_face(plan.contact_pos, side))

    def update(self, now: float, dt: float, live=None) -> dict:
        """live: the player's PaddleState (calibrated board) or None."""
        m = self.m
        b = m.ball
        skel = {}
        for side in ("player", "bot"):
            player = side == "player"
            mode = self._mode(side)
            serving = m.state == "serve" and m.server == side
            use_live = live if (player and m.motion_mode) else None
            inp = AnimInput(
                now=now, dt=dt,
                body_x=m.body[side], body_vx=m.body_v[side],
                base_y=PLAYER_BASE_Y if player else BOT_BASE_Y,
                facing=1.0 if player else -1.0,
                hand=m.hand_sign if player else 1.0,
                ball=(b.x, b.y, b.z),
                mode=mode,
                stroke=None if use_live is not None else self._plan(m.plans.get(side), side),
                live=use_live,
                contact=self._contact(side, now),
                serve_ball=(b.x, b.y, b.z) if serving else None,
            )
            skel[side] = self.anim[side].update(inp)
        m.skel = skel
        if m.history:
            m.history[-1].skel = {k: v.copy() for k, v in skel.items()}
        return skel
