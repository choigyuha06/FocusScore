import time
import threading
from collections import deque
from dataclasses import dataclass
try:
    from pynput import keyboard,mouse
except ImportError:
    keyboard=None
    mouse=None
@dataclass
class InputSnapshot:
    timestamp:float
    keys:int
    clicks:int
    mouse_dist:float
class InputMonitor:
    def __init__(self,window_sec:int=10):
        self.window_sec=window_sec
        self.lock=threading.Lock()
        self.key_events=deque()
        self.click_events=deque()
        self.mouse_moves=deque()
        self._mouse_last=None
        self._stop=False
        self.k_listener=None
        self.m_listener=None
    def _on_press(self,key):
        with self.lock:
            self.key_events.append(time.time())
    def _on_click(self,x,y,button,pressed):
        if pressed:
            with self.lock:
                self.click_events.append(time.time())
    def _on_move(self,x,y):
        now=time.time()
        if self._mouse_last is None:
            self._mouse_last=(x,y,now)
            return
        lx,ly,lt=self._mouse_last
        dist=((x-lx)**2+(y-ly)**2)**0.5
        with self.lock:
            self.mouse_moves.append((now,dist))
        self._mouse_last=(x,y,now)
    def start(self):
        if keyboard is None or mouse is None:
            raise RuntimeError("pynput not installed. pip install pynput")
        self.k_listener=keyboard.Listener(on_press=self._on_press)
        self.m_listener=mouse.Listener(on_click=self._on_click,on_move=self._on_move)
        self.k_listener.start()
        self.m_listener.start()
        threading.Thread(target=self._gc_loop,daemon=True).start()
    def _gc_loop(self):
        while not self._stop:
            cutoff=time.time()-self.window_sec
            with self.lock:
                while self.key_events and self.key_events[0]<cutoff:
                    self.key_events.popleft()
                while self.click_events and self.click_events[0]<cutoff:
                    self.click_events.popleft()
                while self.mouse_moves and self.mouse_moves[0][0]<cutoff:
                    self.mouse_moves.popleft()
            time.sleep(0.5)
    def snapshot(self)->'InputSnapshot':
        with self.lock:
            ts=time.time()
            keys=len(self.key_events)
            clicks=len(self.click_events)
            mouse_dist=sum(d for _,d in self.mouse_moves)
            return InputSnapshot(timestamp=ts,keys=keys,clicks=clicks,mouse_dist=mouse_dist)
    def stop(self):
        self._stop=True
        try:
            if self.k_listener: self.k_listener.stop()
            if self.m_listener: self.m_listener.stop()
        except Exception:
            pass
