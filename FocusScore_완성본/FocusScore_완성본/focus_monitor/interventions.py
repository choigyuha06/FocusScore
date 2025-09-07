import time
from dataclasses import dataclass
try:
    from plyer import notification
except ImportError:
    notification=None
@dataclass
class InterveneConfig:
    low:int=60
    very_low:int=40
    low_duration_sec:int=60
    very_low_duration_sec:int=20
class InterventionEngine:
    def __init__(self,cfg:InterveneConfig):
        self.cfg=cfg
        self.low_since=None
        self.vlow_since=None
    def _notify(self,title,msg):
        if notification:
            try:
                notification.notify(title=title,message=msg,timeout=5)
            except Exception:
                pass
        print(f"[NOTIFY] {title}: {msg}")
    def update(self,focus_score:int):
        now=time.time()
        if focus_score<self.cfg.very_low:
            self.vlow_since=self.vlow_since or now
            if now-self.vlow_since>self.cfg.very_low_duration_sec:
                self._notify("짧은 휴식 권고","눈을 감고 20초 호흡하세요.(스트레칭 권장)")
                self.vlow_since=None
        else:
            self.vlow_since=None
        if focus_score<self.cfg.low:
            self.low_since=self.low_since or now
            if now-self.low_since>self.cfg.low_duration_sec:
                self._notify("포모도로 제안","25분 집중 후 5분 휴식을 권장합니다.")
                self.low_since=None
        else:
            self.low_since=None
