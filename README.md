# Table Tennis Motion Game

A LilyGO T-Beam S3 Supreme becomes a wireless table tennis paddle. A small 1D CNN
on the ESP32 classifies each swing from the QMI8658 motion sensor and sends it over
Wi-Fi (UDP) to a pygame game on the PC, which turns it into a ball return against a
bot. The score is sent back to the board's OLED.

EPL428 project. The full plan is in [report/Project Plan.docx](report/Project%20Plan.docx).

## Headline numbers

| Metric | Target | Measured |
|---|---|---|
| Accuracy, unseen session | ≥ 85% | – |
| Live-test accuracy on the board | – | – |
| Model size | < 20 KB | – |
| Inference time on the board | < 20 ms | – |
| Onset-to-screen delay | < 400 ms | – |

## Strokes (6 classes)

None, forehand drive, backhand drive, forehand topspin, backhand slice, smash.

## Repository layout

| Path | Content |
|---|---|
| `firmware/` | PlatformIO project, built on the Lab 3 support library |
| `common/` | Python code shared by training and game: protocol, windowing, board link |
| `tools/` | `fake_board.py` (board stand-in), `motion_test.py` (guided motion capture), `make_templates.py` |
| `data/` | Raw CSV recordings (`data/raw/S1/...`, one folder per session) and `windows.npz` |
| `training/` | `make_windows.py`, `train.py`, `evaluate.py`, `export_tflite.py` |
| `game/` | pygame game and bots |
| `results/` | The 8 plots as PNG and `metrics.json` |
| `docs/` | GitHub Pages site |
| `report/` | Project plan, report PDF and slides |

## Reproduce

Run every Python command from the repository root.

```
pip install -r requirements.txt
cd firmware && pio run -t upload && cd ..             # flash the board
```

**Network.** Copy `firmware/src/secrets.example.h` to `firmware/src/secrets.h`
(git-ignored) and put in a 2.4 GHz network the board should join, such as a
home router or phone hotspot; the PC can be on the same network by cable. If
that network is not found, the board hosts its own `TTPaddle-XXXX` (password
`pingpong428`) for the PC to join. The PC finds the board automatically, and
the OLED shows the network and IP after power-on.

**Wi-Fi or Bluetooth.** The default firmware runs both at once, under the same
`TTPaddle-XXXX` name; the board answers on whichever link the PC talks on.
Commands use Wi-Fi by default; add `--board ble` (or `--board ble:TTPaddle-XXXX`
to pick one board) for Bluetooth. No pairing in Windows settings is needed.
Messages are the same on both links.

```
python -m game.main --input board               # over Wi-Fi
python -m game.main --input board --board ble   # over Bluetooth
```

With both radios on, Wi-Fi power save must stay on, which delays PC -> board
messages (hello, score) but not the board's samples and swings. For a single
link, flash `pio run -e t-beams3-supreme-wifi -t upload` or `-e t-beams3-supreme-ble`.

**Step 1: record data.** Power the board from its battery, then:

```
python -m training.record --check 60                  # link check: <1% lost, 200 Hz, no clipping
python -m training.record --session 1 --notes "fresh, standing close"   # about 25 minutes
python -m training.make_windows --check S1            # 95-105 swings per class + plot
python -m training.make_windows                       # all sessions -> data/windows.npz
```

**Data plan (single person).** All data comes from one player, recorded in 5
sessions on different days. Between sessions the board is re-taped and stance,
grip and freshness vary. The model is evaluated leave-one-session-out, and the
live test uses a sixth day. Accuracy on other people is not measured; the
report says so in its limits section.

No board at hand? `python -m tools.fake_board` stands in for it on localhost;
add `--board 127.0.0.1` to the commands above.

**Play the game.**

```
python -m game.main --board ble          # menu: B board, C calibrate, rival (Left/Right), Enter
python -m game.main                      # menu: rival (Left/Right), input (K/B/D), C calibrate, Enter
python -m game.main --input board        # play with the board (switches it to Play mode)
python -m game.main --input demo         # watch the auto player
python -m game.main --level easy         # a plain easy/medium/hard bot, no rating
```

**Rivals and skill.** You play a ladder of eight rival bots (`game/career.py`),
each with its own look and style, from Pip (gentle drives) to Nova (the
champion). Beat a rival to unlock the next. Every match moves your skill
rating, Elo style; progress is saved in `data/profile.json` (git-ignored).

**Presentation.** A real-time 3D renderer (OpenGL 3.3 through moderngl,
`game/gl3d/`) with a shadowed key light, a hall with tiered stands and a
crowd that cheers on points. The default camera sits above and behind your own
player, who is drawn slightly see-through so the ball is never hidden; V
cycles to a close first-person view and a top-down view. Rallies of 5+ shots
and smash winners get a slow-motion replay from a side camera (any key or
swing skips it). Without OpenGL the game falls back to the 2D renderer
(`--renderer 2d` forces it).

**Animation.** Both players are full skeletons animated by `game/anim.py`:
athletic ready stance, side-shuffle footwork, split step, backswing, contact
in front of the body and follow-through for 13 stroke types (drives, loops,
chops, pushes, blocks, smash, lob, serve with a toss), arms by two-bone IK
that never pass through the body, head tracking the ball, and reactions after
points. `game/choreo.py` feeds the match state to the animators each frame.

**Your swing decides the shot (calibrated board).** Press C in the menu once
to calibrate: hold the ready pose still with the red face towards the screen,
then push the paddle straight at the screen. From then on the board's motion
is tracked in the world frame (`game/motion.py`: orientation, velocity and
swing path at 200 Hz, `PaddleState`) and the on-screen paddle follows yours.
At contact the real paddle's velocity and face go through a rubber-contact
model (`game/strike.py`): the ball leaves the way you sent it, brushing up
gives topspin, cutting down gives backspin, a sideways brush gives sidespin, a
fast downward swing at a high ball smashes, and holding the paddle still
blocks. Swinging early or late is punished by the physics itself (the paddle
is slowing down or still coming back). A small assist pulls only near misses
onto the table. Position is not tracked (one sensor cannot), so your feet move
for you, to the forehand or backhand side depending on which face you show.
The calibration is saved in `data/paddle_calib.json` (git-ignored).

**Ball physics.** `game/physics.py` models drag, the Magnus effect of topspin,
backspin and sidespin, and spin-dependent bounces (topspin kicks forward and
low, backspin checks and sits up). The bots read the spin you put on the ball
and pick strokes to cope with it, and make more errors against heavy spin.

**With the board.** The board decides *which* stroke, *when* and *how hard*;
the game moves your feet to the ball (A/D or the arrows override). A motion
test (`python -m tools.motion_test`) showed why: each stroke rotates the paddle
about its own axis, so strokes are easy to tell apart, but one sensor on the
paddle cannot tell where the hand is. Until the board's CNN is trained, strokes
are recognised from your own example swings (`python -m tools.make_templates`
builds `data/stroke_templates.json`; 14 of 18 test swings recognised
leave-one-out). Power comes from how hard you swing (a wrist flick under 1.6 g
goes into the net), and the swing animation starts the moment you swing.

An amber target shows where the bot's ball will bounce on your side, and a
ghost paddle with a height line shows where you will meet it. Move with A/D or
the arrow keys (with the board, use your free hand): your reach is about 0.6 m,
shown by the rail behind your end line, and a ball beyond it is a miss. Start
your swing as the ring closes on the ball. Timing aims the shot (early =
cross-court, late = down the line) and power sets its depth; a cyan marker
shows where it will land. Keyboard strokes: J forehand drive, F backhand drive,
U forehand topspin, V backhand slice, Space smash; hold longer for more power.
V switches between the 3D view and the top-down view; "Assist" movement in the
menu moves your player automatically. Until the model is on the board, board
swings are played as forehand or backhand drives depending on the ball's side,
with your real timing and power.

_Steps 2 to 5 are filled in as they are built._

## Game

| File | Content |
|---|---|
| `game/physics.py` | Ball flight with drag and spin, bounce, net and out checks, shot aiming |
| `game/shots.py` | Stroke table and timing rules: within 120 ms clean, 120-250 ms weak, over 250 ms miss; early goes cross-court, late down the line |
| `game/bots.py` | Easy / medium / hard scripted opponents |
| `game/match.py` | Movement and reach, serves, rally rules, scoring to 11 (win by 2, serve every 2 points) |
| `game/link.py` | Keyboard, board and demo inputs; swing onset on the PC clock |
| `game/motion.py` | Swing power, direction and onset from the board's raw stream |
| `game/stroke_id.py` | Stroke recognition from your example swings (k nearest neighbours) |
| `game/render.py`, `sounds.py` | 3D arena and top-down views, landing and hitting guides, swing animation, HUD, sounds |
| `game/rally_log.py` | Logs every return to `data/rallies/` for the learned bot |

The board's swing message arrives about 0.3 s after the swing starts. The ball
waits at your paddle (at most 0.6 s) until the message is in, and the swing is
judged by its onset time, so the delay never makes a hit late.

## Firmware

The BOOT button cycles **Record → Play → Test**. Sampling runs at 200 Hz in its
own FreeRTOS task, so OLED refreshes and Wi-Fi never delay a sample. The swing
detector (`firmware/src/swing_detector.h`) and the training windows
(`common/windowing.py`) use identical rules: rotation above 250 dps for 3
samples, 0.2 s before and 0.3 s after onset, 300 ms dead time.

| UDP message | Direction | Content |
|---|---|---|
| `R` raw | board → PC | 10 samples (t_ms + 6 axes, fixed point), Record mode |
| `S` swing | board → PC | seq, age_ms since onset, class, confidence, power, 6 probabilities (16 bytes) |
| `B` status | board → PC | mode, battery, sample/failure/drop counters, once per second |
| `H` / `L` / `C` / `T` | PC → board | hello + mode, recording label, score, live-test prompt |

Layouts: `firmware/src/protocol.h` and `common/protocol.py`.

## Hardware

- LilyGO T-Beam S3 Supreme V3.0 (ESP32-S3, QMI8658 IMU, SH1106 OLED)
- 18650 cell in the board's holder; no USB cable while swinging
- Board taped to a paddle-sized handle with a wrist strap

## Licenses

Lab support code in `firmware/lib/Lab3Support` is MIT licensed, see
[firmware/LICENSE_LAB_CODE.txt](firmware/LICENSE_LAB_CODE.txt). The bundled
libraries (SensorLib, XPowersLib, U8g2) keep their own licenses in their folders.
