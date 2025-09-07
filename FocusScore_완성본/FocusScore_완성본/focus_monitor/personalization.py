import json
import numpy as np
from dataclasses import dataclass,asdict
from pathlib import Path
from .features.aggregator import FeatureVector
@dataclass
class UserBaseline:
    perclos_mean:float
    perclos_std:float
    ear_mean:float
    ear_std:float
    keys_rate_mean:float
    keys_rate_std:float
    mouse_rate_mean:float
    mouse_rate_std:float
    click_rate_mean:float
    click_rate_std:float
    switch_mean:float
    switch_std:float
def compute_baseline(vectors:list[FeatureVector])->'UserBaseline':
    import numpy as np
    arr=np.array([[v.perclos,v.ear_mean,v.keys_rate,v.mouse_rate,v.click_rate,v.switch_count] for v in vectors],dtype=float)
    m=arr.mean(axis=0)
    s=arr.std(axis=0)+1e-6
    return UserBaseline(perclos_mean=m[0],perclos_std=s[0],ear_mean=m[1],ear_std=s[1],keys_rate_mean=m[2],keys_rate_std=s[2],mouse_rate_mean=m[3],mouse_rate_std=s[3],click_rate_mean=m[4],click_rate_std=s[4],switch_mean=m[5],switch_std=s[5])
def save_baseline(baseline:'UserBaseline',path:Path):
    path.write_text(json.dumps(asdict(baseline),ensure_ascii=False,indent=2))
def load_baseline(path:Path)->'UserBaseline|None':
    if not path.exists():
        return None
    d=json.loads(path.read_text())
    return UserBaseline(**d)
def personalize_features(v:'FeatureVector',baseline:'UserBaseline')->np.ndarray:
    z_perclos=(v.perclos-baseline.perclos_mean)/baseline.perclos_std
    z_ear=(baseline.ear_mean-v.ear_mean)/baseline.ear_std
    z_keys=(v.keys_rate-baseline.keys_rate_mean)/baseline.keys_rate_std
    z_mouse=(v.mouse_rate-baseline.mouse_rate_mean)/baseline.mouse_rate_std
    z_click=(v.click_rate-baseline.click_rate_mean)/baseline.click_rate_std
    z_switch=(v.switch_count-baseline.switch_mean)/baseline.switch_std
    feat=np.array([z_perclos,z_ear,z_keys,z_mouse,z_click,z_switch,float(v.unrelated)],dtype=np.float32)
    return feat
