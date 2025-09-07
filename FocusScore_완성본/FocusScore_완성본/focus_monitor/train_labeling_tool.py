"""
Interactive labeling tool:
- Shows webcam preview with overlay (state, FS bar, instructions)
- Press 'F' -> label=Focused(1), 'D' -> label=Distracted(0), 'C' -> clear label
- Writes feature + label rows to CSV under ./logs/
- 'S' to force flush, 'Q'/Esc to quit
"""
from __future__ import annotations
import os, sys, time, csv, traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2  # GUI preview

from .config import cfg
from .data.webcam import WebcamEyeTracker
from .data.input_monitor import InputMonitor
from .data.window_monitor import WindowSwitchMonitor
from .features.aggregator import build_features
from .heuristic import score_from_raw
from .personalization import personalize_features  # not used now, but kept for future

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

FIELDS = [
    "ts",
    "label",          # 1=Focused, 0=Distracted, '' (empty)=unlabeled
    "perclos",
    "ear_mean",
    "switch_count",
    "keys_rate",
    "mouse_rate",
    "unrelated",
    "focus_score",    # heuristic FS for reference
]

def _norm_eye(eye):
    if eye is None:
        return SimpleNamespace(
            ear_left=0.0, ear_right=0.0, blink=False, gaze_x=0.0, gaze_y=0.0
        )
    if isinstance(eye, dict):
        ear = eye.get("ear", 0.0)
        return SimpleNamespace(
            ear_left=eye.get("ear_left", ear),
            ear_right=eye.get("ear_right", ear),
            blink=eye.get("blink", False),
            gaze_x=eye.get("gaze_x", 0.0),
            gaze_y=eye.get("gaze_y", 0.0),
        )
    return eye

def main(window_sec: int = 10, outfile: Path | None = None):
    print("[tool] Starting labeling tool…")
    cam = WebcamEyeTracker(
        cam_idx=cfg.video.camera_index,
        ear_close_threshold=cfg.video.ear_close_threshold,
        perclos_window_sec=cfg.video.perclos_window_sec,
        fps=cfg.video.fps,
    )
    print("[tool] Webcam opened")

    im = InputMonitor(window_sec=window_sec); im.start()
    wm = WindowSwitchMonitor(window_sec=window_sec, unrelated_keywords=cfg.context.unrelated_keywords)

    if outfile is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        outfile = LOG_DIR / f"labeled_features_{stamp}.csv"

    # CSV init
    new_file = not outfile.exists()
    f = outfile.open("a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()
    print(f"[tool] Logging to: {outfile.resolve()}")

    label = None  # None=unlabeled, 1=Focused, 0=Distracted
    count_written = 0

    print("[tool] Shortcuts: F=Focused, D=Distracted, C=Clear, S=Save/Flush, Q/Esc=Quit")

    try:
        while True:
            loop_t0 = time.time()

            # snapshots
            try:
                eye = _norm_eye(cam.read_metrics())
            except Exception as e:
                print("[warn] cam.read_metrics failed:", e)
                eye = _norm_eye(None)

            try:
                perclos_tuple = cam.perclos()
            except Exception as e:
                print("[warn] cam.perclos failed:", e)
                perclos_tuple = (0.0, 0.0)

            try:
                inp = im.snapshot()
            except Exception as e:
                print("[warn] InputMonitor.snapshot failed:", e)
                inp = {}

            try:
                win = wm.poll()
            except Exception as e:
                print("[warn] WindowSwitchMonitor.poll failed:", e)
                win = {}

            # build features (best-effort)
            try:
                feat = build_features(eye, perclos_tuple, inp, win, window_sec)
                perclos = float(getattr(feat, "perclos", 0.0))
                ear_mean = float(getattr(feat, "ear_mean", 0.0))
                switch_count = int(getattr(feat, "switch_count", 0))
                keys_rate = float(getattr(feat, "keys_rate", 0.0))
                mouse_rate = float(getattr(feat, "mouse_rate", 0.0))
                unrelated = int(getattr(feat, "unrelated", 0))
            except Exception as e:
                # fall back minimal
                print("[warn] build_features failed, using minimal feat:", e)
                perclos = float(perclos_tuple[0]) if perclos_tuple else 0.0
                ear_mean = (getattr(eye, "ear_left", 0.0) + getattr(eye, "ear_right", 0.0)) / 2.0
                switch_count = int(win.get("switch_count", 0)) if isinstance(win, dict) else 0
                keys_rate = float(inp.get("keys_rate", 0.0)) if isinstance(inp, dict) else 0.0
                mouse_rate = float(inp.get("mouse_rate", 0.0)) if isinstance(inp, dict) else 0.0
                unrelated = int(win.get("unrelated", 0)) if isinstance(win, dict) else 0

            fs = int(
                score_from_raw(
                    perclos=perclos,
                    ear_mean=ear_mean,
                    switch_count=switch_count,
                    keys_rate=keys_rate,
                    mouse_rate=mouse_rate,
                    unrelated=bool(unrelated),
                )
            )

            # write row if labeled
            row = dict(
                ts=datetime.now().isoformat(timespec="seconds"),
                label="" if label is None else int(label),
                perclos=perclos,
                ear_mean=ear_mean,
                switch_count=switch_count,
                keys_rate=keys_rate,
                mouse_rate=mouse_rate,
                unrelated=unrelated,
                focus_score=fs,
            )
            w.writerow(row)
            count_written += 1

            # preview
            frame = getattr(cam, "last_frame", None)
            if frame is not None:
                overlay = frame.copy()

                # bbox/landmarks if available
                box = getattr(cam, "last_bbox", None)
                if box:
                    x0, y0, x1, y1 = box
                    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 255, 0), 2)
                lm = getattr(cam, "last_landmarks_px", None)
                if lm:
                    eye_idx = [33,133,159,145,362,263,386,374]
                    for i in eye_idx:
                        if 0 <= i < len(lm):
                            cv2.circle(overlay, lm[i], 2, (0, 255, 255), -1)

                # label banner
                color = (128,128,128)
                text_label = "UNLABELED"
                if label == 1:
                    color = (0,200,0); text_label = "FOCUSED(1)"
                elif label == 0:
                    color = (0,0,255); text_label = "DISTRACTED(0)"
                cv2.rectangle(overlay, (10,10), (270,40), color, -1)
                cv2.putText(overlay, text_label, (16,34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

                # FS bar
                cv2.rectangle(overlay, (16, 60), (216, 80), (255,255,255), 1)
                cv2.rectangle(overlay, (16, 60), (16 + int(max(0,min(100,fs))*2), 80), (0,200,0), -1)
                cv2.putText(overlay, f"FS={fs}", (222,78), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

                # instructions
                cv2.putText(overlay, "F:Focused  D:Distracted  C:Clear  S:Save  Q/Esc:Quit",
                            (16, overlay.shape[0]-16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

                cv2.imshow("Labeling Tool", overlay)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    print("\n[tool] Quit by user.")
                    break
                elif key in (ord('f'), ord('F')):
                    label = 1
                elif key in (ord('d'), ord('D')):
                    label = 0
                elif key in (ord('c'), ord('C')):
                    label = None
                elif key in (ord('s'), ord('S')):
                    f.flush()
                    os.fsync(f.fileno())
                    print(f"[tool] Flushed to disk. rows={count_written}")
            else:
                # no frame (shouldn't happen normally), just sleep a bit
                time.sleep(0.05)

            # tick pacing
            dt = time.time() - loop_t0
            time.sleep(max(0.0, cfg.runtime.update_period_sec - dt))

    except KeyboardInterrupt:
        print("\n[tool] Stopped by user.")
    except Exception as e:
        print("[tool][ERROR]", e)
        traceback.print_exc()
    finally:
        try: im.stop()
        except: pass
        try: cam.release()
        except: pass
        try: cv2.destroyAllWindows()
        except: pass
        try:
            f.flush(); os.fsync(f.fileno()); f.close()
        except: pass
        print(f"[tool] Wrote {count_written} rows to {outfile.resolve()}")

if __name__ == "__main__":
    main()
