from dataclasses import dataclass
from pathlib import Path
@dataclass
class VideoConfig:
    camera_index:int=0
    fps:int=30
    perclos_window_sec:int=10
    ear_close_threshold:float=0.18
@dataclass
class InputConfig:
    agg_window_sec:int=10
@dataclass
class ContextConfig:
    switch_count_window_sec:int=10
    unrelated_keywords:tuple=("youtube","netflix","instagram","twitter","tiktok","game")
@dataclass
class RuntimeConfig:
    update_period_sec:float=0.5
    smoothing_window:int=5
    min_latency_sec:float=0.2
@dataclass
class PersonalizationConfig:
    calibrate_minutes:int=3
    profile_path:Path=Path("./focus_monitor_user_profile.json")
@dataclass
class Thresholds:
    low:int=60
    very_low:int=40
@dataclass
class PomodoroConfig:
    focus_minutes:int=25
    break_minutes:int=5
@dataclass
class Paths:
    model_dir:Path=Path("./models")
    logs_dir:Path=Path("./logs")
@dataclass
class Config:
    video=VideoConfig()
    inputs=InputConfig()
    context=ContextConfig()
    runtime=RuntimeConfig()
    personal=PersonalizationConfig()
    thresholds=Thresholds()
    pomo=PomodoroConfig()
    paths=Paths()
cfg=Config()
