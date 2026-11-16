"""Shared data contracts between animation (game/anim.py), the match (game/match.py)
and the renderers (game/gl3d/, game/render.py).

World frame, metres:
    x  across the table, 0 on the centre line, + to the player's right
    y  along the table, 0 at the player's end line, physics.TABLE_L at the bot's end
    z  up; 0 is the table surface, the floor is at physics.FLOOR_Z (-0.76)

A player is about 1.70 m tall: feet on the floor (z = -0.76), pelvis near z = 0.17,
shoulders near z = 0.60, top of the head near z = 0.94 when standing upright.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .paddle_state import PaddleState

Vec = tuple[float, float, float]

JOINTS = (
    "pelvis", "spine", "chest", "neck", "head",
    "l_shoulder", "l_elbow", "l_wrist", "l_hand",
    "r_shoulder", "r_elbow", "r_wrist", "r_hand",
    "l_hip", "l_knee", "l_ankle", "l_toe",
    "r_hip", "r_knee", "r_ankle", "r_toe",
)

# Parent -> child pairs; renderers draw one limb segment per bone.
BONES = (
    ("pelvis", "spine"), ("spine", "chest"), ("chest", "neck"), ("neck", "head"),
    ("chest", "l_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("l_wrist", "l_hand"),
    ("chest", "r_shoulder"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("r_wrist", "r_hand"),
    ("pelvis", "l_hip"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("l_ankle", "l_toe"),
    ("pelvis", "r_hip"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("r_ankle", "r_toe"),
)

# Stroke vocabulary shared by the animation, the match and the shot physics.
STROKE_KINDS = (
    "fh_drive", "bh_drive",      # flat-ish attacking strokes
    "fh_loop", "bh_loop",        # heavy topspin, low-to-high
    "fh_chop", "bh_chop",        # backspin, high-to-low with an open face
    "fh_push", "bh_push",        # short backspin push over the table
    "fh_block", "bh_block",      # short, nearly still paddle
    "smash",                     # high ball, hit hard and down
    "lob",                       # defensive high ball
    "serve",
)
# The old 1..5 stroke classes (board model, keyboard, bots) in the new vocabulary.
CLASS_TO_KIND = {1: "fh_drive", 2: "bh_drive", 3: "fh_loop", 4: "bh_chop", 5: "smash"}


@dataclass
class PaddlePose:
    center: Vec        # centre of the blade
    normal: Vec        # unit outward normal of the forehand (red) rubber; the backhand rubber is black
    handle: Vec        # unit axis from the grip towards the blade tip


@dataclass
class Skeleton:
    """One player's pose for one frame: every name in JOINTS -> world position."""
    joints: dict[str, Vec]
    facing: Vec                    # unit horizontal direction the body faces (player ~ +y, bot ~ -y)
    head_dir: Vec                  # unit direction the eyes look (towards the ball)
    paddle: PaddlePose
    paddle_hand: str = "r"         # "r" or "l": the hand holding the paddle

    def copy(self) -> "Skeleton":
        return Skeleton(dict(self.joints), self.facing, self.head_dir,
                        PaddlePose(self.paddle.center, self.paddle.normal, self.paddle.handle), self.paddle_hand)


@dataclass
class StrokePlan:
    """A keyframed stroke (bots, keyboard, and the board before calibration)."""
    kind: str                      # one of STROKE_KINDS
    contact_time: float            # game clock time of ball contact
    contact_pos: Vec               # ball position at contact
    power: float = 0.6             # 0..1, bigger swing
    start_time: float | None = None    # when the swing began (None: the animator picks a natural backswing)


@dataclass
class AnimInput:
    """Everything the animator needs for one frame of one player."""
    now: float
    dt: float
    body_x: float                  # sideways position of the body centre
    body_vx: float                 # sideways velocity (footwork)
    base_y: float                  # y of the feet (player about -0.62, bot about TABLE_L + 0.62)
    facing: float                  # +1 faces +y (the player), -1 faces -y (the bot)
    hand: float                    # +1 right-handed, -1 left-handed (in the player's own frame)
    ball: Vec                      # ball position now (head tracking)
    mode: str = "rally"            # "rally" | "serve_wait" | "point_won" | "point_lost" | "idle"
    stroke: StrokePlan | None = None
    live: PaddleState | None = None            # the player's real paddle (calibrated board)
    contact: tuple[float, Vec] | None = None   # (time, ball position) of the next expected contact
    serve_ball: Vec | None = None              # ball position while this player holds / tosses it to serve
    extra: dict = field(default_factory=dict)  # room for later hints without breaking the contract
