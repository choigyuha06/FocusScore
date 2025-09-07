import time
from dataclasses import dataclass
@dataclass
class FeatureVector:
    timestamp:float
    perclos:float
    ear_mean:float
    keys:int
    clicks:int
    mouse_dist:float
    switch_count:int
    unrelated:int
    keys_rate:float
    click_rate:float
    mouse_rate:float
def build_features(eye_snapshot,perclos_tuple,input_snapshot,win_snapshot,window_sec:int)->'FeatureVector':
    perclos,buf_len=perclos_tuple
    ear_mean=float(0.5*((eye_snapshot.ear_left if eye_snapshot else 0.0)+(eye_snapshot.ear_right if eye_snapshot else 0.0)))
    keys=input_snapshot.keys if input_snapshot else 0
    clicks=input_snapshot.clicks if input_snapshot else 0
    mouse_dist=input_snapshot.mouse_dist if input_snapshot else 0.0
    switch_count=win_snapshot.get("switch_count",0) if win_snapshot else 0
    unrelated=win_snapshot.get("unrelated_active",0) if win_snapshot else 0
    w=float(max(window_sec,1))
    return FeatureVector(timestamp=time.time(),perclos=perclos,ear_mean=ear_mean,keys=keys,clicks=clicks,mouse_dist=mouse_dist,switch_count=switch_count,unrelated=unrelated,keys_rate=keys/w,click_rate=clicks/w,mouse_rate=mouse_dist/w)
