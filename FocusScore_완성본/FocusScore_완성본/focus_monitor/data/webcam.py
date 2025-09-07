# 상단 import
from __future__ import annotations
import cv2, time, math
from collections import deque
from types import SimpleNamespace
try:
    import mediapipe as mp
except Exception:
    mp = None

def _dist(a, b):
    dx, dy = a[0]-b[0], a[1]-b[1]
    return math.hypot(dx, dy)

def _ear_from_landmarks(pts, left=True):
    """
    MediaPipe FaceMesh 468 랜드마크 기반 EAR.
    left eye: 33-133 (가로), (159-145),(158-153) (세로)
    right eye: 263-362 (가로), (386-374),(385-380) (세로)
    """
    if left:
        h = _dist(pts[33], pts[133])
        v1 = _dist(pts[159], pts[145])
        v2 = _dist(pts[158], pts[153])
    else:
        h = _dist(pts[263], pts[362])
        v1 = _dist(pts[386], pts[374])
        v2 = _dist(pts[385], pts[380])
    if h <= 1e-6:
        return 0.0
    return (v1 + v2) / (2.0 * h)

class WebcamEyeTracker:
    def __init__(self, cam_idx=0, ear_close_threshold=0.21, perclos_window_sec=60, fps=30):
        self.cam_idx = cam_idx
        self.ear_close_threshold = ear_close_threshold
        self.perclos_window_sec = perclos_window_sec
        self.fps = fps
        # 백엔드 순차 시도(DShow→MSMF→ANY)
        self.cap = None
        for name, api in [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", 0)]:
            cap = cv2.VideoCapture(self.cam_idx, api)
            if cap is not None and cap.isOpened():
                self.cap = cap
                print(f"[webcam] opened idx={self.cam_idx} backend={name}")
                break
            if cap is not None:
                cap.release()
        if self.cap is None:
            raise RuntimeError("Camera open failed")

        self.last_frame = None
        self.last_landmarks_px = None
        self.last_bbox = None

        self._mp = mp
        self._face_mesh = None
        if self._mp is not None:
            self._face_mesh = self._mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )

        # PERCLOS 버퍼: (timestamp, closed_bool)
        self._closed_buf = deque()

    def read_metrics(self):
        ok, frame = self.cap.read()
        if not ok:
            time.sleep(0.05)
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError("Camera frame grab failed")
        self.last_frame = frame

        ear_l = ear_r = 0.0
        blink = False
        self.last_landmarks_px, self.last_bbox = None, None

        if self._face_mesh is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self._face_mesh.process(rgb)
            if res.multi_face_landmarks:
                h, w = frame.shape[:2]
                lm = res.multi_face_landmarks[0]
                pts = [(int(p.x*w), int(p.y*h)) for p in lm.landmark]
                self.last_landmarks_px = pts
                xs = [x for x,_ in pts]; ys = [y for _,y in pts]
                self.last_bbox = (min(xs), min(ys), max(xs), max(ys))

                ear_l = _ear_from_landmarks(pts, left=True)
                ear_r = _ear_from_landmarks(pts, left=False)
                blink = (ear_l < self.ear_close_threshold) and (ear_r < self.ear_close_threshold)

        # PERCLOS 버퍼 업데이트
        now = time.time()
        self._closed_buf.append((now, blink))
        # 윈도우 밖 샘플 제거
        cut = now - self.perclos_window_sec
        while self._closed_buf and self._closed_buf[0][0] < cut:
            self._closed_buf.popleft()

        # 여기서는 메트릭만 반환(실제 스코어는 상위에서 계산)
        return SimpleNamespace(
            ear_left=float(ear_l),
            ear_right=float(ear_r),
            blink=bool(blink),
        )

    def perclos(self):
        """(P_now, P_window) 반환. 여기선 동일값으로 사용."""
        if not self._closed_buf:
            return (0.0, 0.0)
        closed = sum(int(b) for _, b in self._closed_buf)
        total = len(self._closed_buf)
        p = closed / max(1, total)
        return (p, p)

    def release(self):
        try:
            if self._face_mesh is not None:
                self._face_mesh.close()
        except Exception:
            pass
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
