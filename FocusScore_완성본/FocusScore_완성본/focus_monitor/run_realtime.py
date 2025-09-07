"""
Realtime loop:
1) Load GB model + baseline (+ optional LSTM TorchScript)
2) Start webcam/input/window monitors
3) Every update_period_sec: build feature -> personalize -> predict -> focus_score
4) Trigger interventions
"""
import cv2, os, sys, time, traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

# --------- bootstrap logs (가장 위에서 즉시 출력) ---------
print(f"[boot] run_realtime.py executing from: {__file__}", flush=True)
print(f"[boot] python: {sys.executable}", flush=True)
print(f"[boot] pid={os.getpid()} cwd={os.getcwd()}", flush=True)
os.environ.setdefault("PYTHONFAULTHANDLER", "1")  # 예외 시 스택 자동 출력

# 강제 언버퍼링(윈도우/파워쉘에서 출력이 안 보이는 경우 방지)
# 터미널에서: python -u -X dev -m focus_monitor.run_realtime 권장
try:
    from .config import cfg
    print("[boot] imported config", flush=True)
    from .data.webcam import WebcamEyeTracker
    print("[boot] imported webcam", flush=True)
    from .data.input_monitor import InputMonitor
    print("[boot] imported input monitor", flush=True)
    from .data.window_monitor import WindowSwitchMonitor
    print("[boot] imported window monitor", flush=True)
    from .features.aggregator import build_features
    print("[boot] imported features.aggregator", flush=True)
    from .personalization import personalize_features
    print("[boot] imported personalization", flush=True)
    from .focus_score import FocusEngine
    print("[boot] imported FocusEngine", flush=True)
    from .interventions import InterventionEngine, InterveneConfig
    print("[boot] imported interventions", flush=True)
    from .heuristic import score_from_raw
    print("[boot] imported heuristic", flush=True)
except Exception as e:
    print("[FATAL] Import failure during bootstrap:", e, flush=True)
    traceback.print_exc()
    sys.exit(1)


def _ok(msg: str):
    print(f"[ok] {msg}", flush=True)


def _step(msg: str):
    print(f"[step] {msg}", flush=True)


def _warn(msg: str):
    print(f"[WARN] {msg}", flush=True)


def _err(msg: str):
    print(f"[ERROR] {msg}", flush=True)


def _norm_eye(eye):
    """cam.read_metrics()가 dict를 돌려줘도 build_features가 기대하는 속성 형태로 맞춰준다."""
    if eye is None:
        return SimpleNamespace(
            ear_left=0.0, ear_right=0.0, blink=False, gaze_x=0.0, gaze_y=0.0
        )
    if isinstance(eye, dict):
        # 기존 dict에 ear 하나만 있으면 좌우 동일값으로 채워줌
        ear = eye.get("ear", 0.0)
        return SimpleNamespace(
            ear_left=eye.get("ear_left", ear),
            ear_right=eye.get("ear_right", ear),
            blink=eye.get("blink", False),
            gaze_x=eye.get("gaze_x", 0.0),
            gaze_y=eye.get("gaze_y", 0.0),
        )
    return eye  # 이미 객체/네임스페이스면 그대로


def run(
    gb_model: str = "models/gb_focus.pkl",
    baseline_path: str = "focus_monitor_user_profile.json",
    lstm_path: str = "models/lstm_smoother.pt",
    window_sec: int = 10,
    show_preview: bool = True # webcam 창 유무 설정
):
    start_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _step(f"Realtime run started at {start_ts}")

    # 0) 엔진 로딩(실패 시 휴리스틱 폴백)
    heur_mode = False
    engine = None
    try:
        _step("Loading ML engine (GB/LSTM/baseline)…")
        engine = FocusEngine(
            Path(gb_model),
            Path(baseline_path),
            Path(lstm_path) if lstm_path else None,
        )
        _ok("ML engine ready")
    except Exception as e:
        _warn(f"ML engine unavailable ({e}). Falling back to heuristic scoring.")
        heur_mode = True

    # 1) 모니터 초기화
    _step("Initializing WebcamEyeTracker…")
    cam = WebcamEyeTracker(
        cam_idx=cfg.video.camera_index,
        ear_close_threshold=cfg.video.ear_close_threshold,
        perclos_window_sec=cfg.video.perclos_window_sec,
        fps=cfg.video.fps,
    )
    # 가능한 경우 캡처 상태 점검
    try:
        cap_ok = getattr(cam, "cap", None) is not None and getattr(cam.cap, "isOpened", lambda: True)()
        _ok(f"Webcam opened={cap_ok}")
        print(f"[DEBUG] cap_ok={cap_ok}")
        if not cap_ok:
            _warn("Webcam not opened. Try changing config.video.camera_index (0/1/2…).")
    except Exception:
        _warn("Cannot verify webcam capture state (isOpened). Proceeding.")

    _step("Starting InputMonitor thread…")
    im = InputMonitor(window_sec=window_sec)
    im.start()
    _ok("InputMonitor started")

    _step("Initializing WindowSwitchMonitor…")
    wm = WindowSwitchMonitor(
        window_sec=window_sec,
        unrelated_keywords=cfg.context.unrelated_keywords,
    )
    _ok("WindowSwitchMonitor ready")

    interv = InterventionEngine(
        InterveneConfig(
            low=cfg.thresholds.low,
            very_low=cfg.thresholds.very_low,
            low_duration_sec=60,
            very_low_duration_sec=20,
        )
    )
    _ok("InterventionEngine ready")

    print("\n[run] Realtime monitoring started. Press Ctrl+C to stop.", flush=True)

    # 2) 메인 루프
    try:
        while True:
            loop_t0 = time.time()

            # (a) 센서 스냅샷
            try:
                eye = cam.read_metrics()
            except Exception as e:
                _warn(f"cam.read_metrics() failed: {e}")
                eye = None

            eye = _norm_eye(eye)

            try:
                perclos_tuple = cam.perclos()
            except Exception as e:
                _warn(f"cam.perclos() failed: {e}")
                perclos_tuple = None

            try:
                inp = im.snapshot()
            except Exception as e:
                _warn(f"InputMonitor.snapshot() failed: {e}")
                inp = None

            try:
                win = wm.poll()
            except Exception as e:
                _warn(f"WindowSwitchMonitor.poll() failed: {e}")
                win = None

            # (b) 피처 구성
            try:
                feat = build_features(eye, perclos_tuple, inp, win, window_sec)
            except Exception as e:
                _err(f"build_features failed: {e}")
                # --- 최소 피처로 휴리스틱만 돌리는 응급 경로 ---
                # perclos_tuple이 (p_now, p_window) 형태라고 가정, 없으면 0
                p_now = 0.0
                if isinstance(perclos_tuple, (tuple, list)) and perclos_tuple:
                    p_now = float(perclos_tuple[0])
                # inp, win이 dict일 수 있음
                keys_rate = (inp or {}).get("keys_rate", 0.0) if isinstance(inp, dict) else 0.0
                mouse_rate = (inp or {}).get("mouse_rate", 0.0) if isinstance(inp, dict) else 0.0
                unrelated = (win or {}).get("unrelated", 0) if isinstance(win, dict) else 0
                fs = score_from_raw(
                    perclos=p_now,
                    ear_mean=(getattr(eye, "ear_left", 0.0) + getattr(eye, "ear_right", 0.0)) / 2.0,
                    switch_count=(win or {}).get("switch_count", 0) if isinstance(win, dict) else 0,
                    keys_rate=keys_rate,
                    mouse_rate=mouse_rate,
                    unrelated=bool(unrelated),
                )
                state = "Focused" if fs >= 60 else ("Distracted" if fs >= 40 else "Highly Distracted")
                p = fs / 100.0
                print(f"[tick] FocusScore={fs:3d}  State={state:<17}  p≈{p:.2f}", flush=True)
                try:
                    interv.update(fs)
                except Exception as e2:
                    _warn(f"Intervention update failed (after BF error): {e2}")
                time.sleep(cfg.runtime.update_period_sec)
                continue  # 다음 틱으로

            # (c) 추론
            try:
                if heur_mode or engine is None:
                    fs = score_from_raw(
                        perclos=getattr(feat, "perclos", 0.0),
                        ear_mean=getattr(feat, "ear_mean", 0.0),
                        switch_count=getattr(feat, "switch_count", 0),
                        keys_rate=getattr(feat, "keys_rate", 0.0),
                        mouse_rate=getattr(feat, "mouse_rate", 0.0),
                        unrelated=bool(getattr(feat, "unrelated", 0)),
                    )
                    state = "Focused" if fs >= 60 else ("Distracted" if fs >= 40 else "Highly Distracted")
                    p = fs / 100.0
                else:
                    Xp = personalize_features(feat, engine.baseline)
                    out = engine.update(Xp)
                    fs, state, p = out["focus_score"], out["state"], out["p_focus"]
            except Exception as e:
                _warn(f"Inference failed ({e}). Switching to heuristic for this tick.")
                fs = score_from_raw(
                    perclos=getattr(feat, "perclos", 0.0),
                    ear_mean=getattr(feat, "ear_mean", 0.0),
                    switch_count=getattr(feat, "switch_count", 0),
                    keys_rate=getattr(feat, "keys_rate", 0.0),
                    mouse_rate=getattr(feat, "mouse_rate", 0.0),
                    unrelated=bool(getattr(feat, "unrelated", 0)),
                )
                state = "Focused" if fs >= 60 else ("Distracted" if fs >= 40 else "Highly Distracted")
                p = fs / 100.0

            # (d) 출력 & 인터벤션
            print(f"[tick] FocusScore={fs:3d}  State={state:<17}  p≈{p:.2f}", flush=True)
            if show_preview:
                frame = getattr(cam, "last_frame", None)
                if frame is not None:
                    overlay = frame.copy()

                    # 얼굴 박스
                    box = getattr(cam, "last_bbox", None)
                    if box:
                        x0, y0, x1, y1 = box
                        cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 255, 0), 2)

                    # 랜드마크(눈 주변 몇 포인트만 강조)
                    lm = getattr(cam, "last_landmarks_px", None)
                    if lm:
                        eye_idx = [33, 133, 159, 145, 362, 263, 386, 374]  # 눈 주변 대표 점
                        for i in eye_idx:
                            if 0 <= i < len(lm):
                                cv2.circle(overlay, lm[i], 2, (0, 255, 255), -1)

                    # 점수 텍스트 + 간단한 바
                    text = f"{state}  FS={fs}  p={p:.2f}"
                    cv2.putText(overlay, text, (16, 32),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.rectangle(overlay, (16, 50), (216, 70), (255, 255, 255), 1)
                    cv2.rectangle(overlay, (16, 50), (16 + int(max(0, min(100, fs)) * 2), 70), (0, 200, 0), -1)

                    cv2.imshow("FocusScore Preview", overlay)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord('q')):
                        print("\n[run] Quit by user (preview window).", flush=True)
                        break

            try:
                interv.update(fs)
            except Exception as e:
                _warn(f"Intervention update failed: {e}")

            # (e) 주기 유지
            dt = time.time() - loop_t0
            sleep_s = max(0.0, cfg.runtime.update_period_sec - dt)
            time.sleep(sleep_s)

    except KeyboardInterrupt:
        print("\n[run] Stopped by user.", flush=True)
    except Exception as e:
        _err(f"Unhandled exception in main loop: {e}")
        traceback.print_exc()
    finally:
        # 3) 정리
        _step("Shutting down…")
        try:
            im.stop()
            _ok("InputMonitor stopped")
        except Exception as e:
            _warn(f"InputMonitor stop failed: {e}")
        try:
            cam.release()
            _ok("Webcam released")
        except Exception as e:
            _warn(f"Webcam release failed: {e}")


if __name__ == "__main__":
    # __main__ 가드가 실제로 실행되는지 가시화
    print("[boot] __main__ guard hit → calling run()", flush=True)
    try:
        run()
    except SystemExit as e:
        _warn(f"SystemExit: {e}")
    except Exception as e:
        _err(f"Fatal during run(): {e}")
        traceback.print_exc()
