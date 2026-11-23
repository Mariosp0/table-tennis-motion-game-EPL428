"""Board vs PC check for the stroke model (plan: they agree on >= 98% of windows).

    python -m tools.board_check                 # board on USB, auto-detected port
    python -m tools.board_check --port COM3

Sends the 100 windows saved by training/export_tflite.py (models/board_check_windows.npz)
to the board over USB, one per line, and compares the board's class with the PC's
8-bit TensorFlow Lite prediction on the same window. Also measures the inference
time on the board and draws its histogram (left half of plot 7).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = ROOT / "models" / "board_check_windows.npz"
RESULTS = ROOT / "results"


def find_port() -> str | None:
    from serial.tools import list_ports
    for p in list_ports.comports():
        if p.vid == 0x303A or "USB Serial" in (p.description or ""):
            return p.device
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    args = ap.parse_args()
    import serial
    port = args.port or find_port()
    if not port:
        print("board not found on USB; give --port COMx")
        return 2
    d = np.load(WINDOWS)
    X, y, pc = d["X"], d["y"], d["pc_pred"]
    print(f"{len(y)} windows -> board on {port}")
    # Set DTR/RTS low before opening: toggling them resets the ESP32-S3.
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = port, 115200, 2
    ser.dtr = False
    ser.rts = False
    ser.open()
    time.sleep(0.5)
    ser.reset_input_buffer()
    board, conf, us = [], [], []
    for i, w in enumerate(X):
        # A leading newline ends any half-received line; the board ignores empty lines.
        line = ("\nW " + " ".join(f"{v:.5f}" for v in w.reshape(-1)) + "\n").encode()
        reply = None
        for _attempt in range(4):
            # The board's USB receive buffer holds 256 bytes and its loop sometimes pauses
            # (screen refresh): send the 2.6 KB line in small chunks, resend if it got lost.
            for k in range(0, len(line), 64):
                ser.write(line[k:k + 64])
                ser.flush()
                time.sleep(0.004)
            end = time.time() + 1.5
            while time.time() < end:
                r = ser.readline().decode(errors="ignore").strip()
                if r.startswith("P ") and len(r.split()) == 10:
                    reply = r.split()
                    break
                if r.startswith("E "):        # the board got an incomplete window: resend
                    break
            if reply is not None:
                break
        if reply is None:
            print(f"no reply for window {i}: is the new firmware with the model flashed?")
            return 1
        board.append(int(reply[1]))
        conf.append(float(reply[2]))
        us.append(int(reply[3]))
    # Per-operator timing of the last inference
    ser.write(b"\nT\n")
    ser.flush()
    end = time.time() + 1.5
    ops = []
    while time.time() < end:
        r = ser.readline().decode(errors="ignore").strip()
        if r.startswith("op "):
            ops.append(r)
    ser.close()
    if ops:
        print("time per operator (last window):")
        for r in ops:
            print("   ", r)
    board, us = np.array(board), np.array(us)
    agree = float((board == pc).mean())
    acc = float((board == y).mean())
    print(f"board and PC agree on {agree * 100:.1f}% of windows (target >= 98%)")
    print(f"board accuracy on these windows {acc * 100:.1f}% (PC {float((pc == y).mean()) * 100:.1f}%)")
    print(f"inference on the board: median {np.median(us) / 1000:.2f} ms, max {us.max() / 1000:.2f} ms (target < 20 ms)")
    if board[0] == 255:
        print("the board answered 'no model': flash the firmware built after export_tflite")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    RESULTS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.hist(us / 1000, bins=25, color="#5b8def")
    ax.axvline(20, color="r", ls="--", lw=0.8, label="target 20 ms")
    ax.set_xlabel("inference time on the board (ms)")
    ax.set_ylabel("windows")
    ax.set_title(f"Plot 7a - inference time on the ESP32-S3 (median {np.median(us) / 1000:.2f} ms)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "7a_inference_time.png", dpi=110)
    metrics_path = RESULTS / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["board_check"] = {"windows": int(len(y)), "agreement": agree, "board_accuracy": acc,
                              "inference_ms_median": float(np.median(us) / 1000),
                              "inference_ms_max": float(us.max() / 1000)}
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print("plot results/7a_inference_time.png and metrics.json updated")
    return 0 if agree >= 0.98 else 1


if __name__ == "__main__":
    sys.exit(main())
