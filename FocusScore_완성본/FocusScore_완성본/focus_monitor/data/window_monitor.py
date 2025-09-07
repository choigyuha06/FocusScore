import time
import platform
from collections import deque
class WindowSwitchMonitor:
    def __init__(self,window_sec:int=10,unrelated_keywords=()):
        self.window_sec=window_sec
        self.unrelated_keywords=tuple(k.lower() for k in unrelated_keywords)
        self.events=deque()
        self.last_title=None
    def _active_title_windows(self):
        try:
            import win32gui
            hwnd=win32gui.GetForegroundWindow()
            title=win32gui.GetWindowText(hwnd)
            return title or ""
        except Exception:
            return ""
    def _active_title_macos(self):
        try:
            from AppKit import NSWorkspace
            return NSWorkspace.sharedWorkspace().activeApplication()["NSApplicationName"]
        except Exception:
            return ""
    def _active_title_linux(self):
        try:
            import subprocess
            wmclass=subprocess.check_output(["xdotool","getactivewindow","getwindowname"]).decode("utf-8","ignore")
            return wmclass.strip()
        except Exception:
            return ""
    def poll(self):
        sys=platform.system()
        if sys=="Windows":
            title=self._active_title_windows()
        elif sys=="Darwin":
            title=self._active_title_macos()
        else:
            title=self._active_title_linux()
        now=time.time()
        if title and title!=self.last_title:
            self.events.append((now,title))
            self.last_title=title
        cutoff=now-self.window_sec
        while self.events and self.events[0][0]<cutoff:
            self.events.popleft()
        count=len(self.events)
        unrelated=int(any(k in (title or "").lower() for k in self.unrelated_keywords))
        return {"timestamp":now,"active_title":title,"switch_count":count,"unrelated_active":unrelated}
