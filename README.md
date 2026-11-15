# Table Tennis Motion Game

A LilyGO T-Beam S3 Supreme becomes a wireless table tennis paddle. A small 1D CNN
on the ESP32 classifies each swing from the QMI8658 motion sensor and sends it over
Wi-Fi (UDP) to a pygame game on the PC, which turns it into a ball return against a
bot or a second player. The score is sent back to the board's OLED.

EPL428 project. The full plan is in [report/Project Plan.docx](report/Project%20Plan.docx).

## Headline numbers

| Metric | Target | Measured |
|---|---|---|
| Accuracy, unseen person | ≥ 85% | – |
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
| `data/` | Raw CSV recordings (`data/raw/P01/...`) and `windows.npz` |
| `training/` | `make_windows.py`, `train.py`, `evaluate.py`, `export_tflite.py` |
| `game/` | pygame game and bots |
| `results/` | The 8 plots as PNG and `metrics.json` |
| `docs/` | GitHub Pages site |
| `report/` | Project plan, report PDF and slides |

## Reproduce

_To be filled in as each step is built._

## Hardware

- LilyGO T-Beam S3 Supreme V3.0 (ESP32-S3, QMI8658 IMU, SH1106 OLED)
- 18650 cell in the board's holder; no USB cable while swinging
- Board taped to a paddle-sized handle with a wrist strap

## Licenses

Lab support code in `firmware/lib/Lab3Support` is MIT licensed, see
[firmware/LICENSE_LAB_CODE.txt](firmware/LICENSE_LAB_CODE.txt). The bundled
libraries (SensorLib, XPowersLib, U8g2) keep their own licenses in their folders.
