import math

W = {
    "perclos": 0.45,
    "ear":     0.10,
    "switch":  0.25,
    "keys":    0.10,
    "mouse":   0.05,
    "unrel":   0.05,
}

def clamp01(x): 
    return max(0.0, min(1.0, x))

def score_from_raw(perclos: float,
                   ear_mean: float,
                   keys_rate: float,
                   mouse_rate: float,
                   switch_count: int,
                   unrelated: int,
                   win_sec: int = 10) -> int:
    perclos_n = clamp01(perclos)
    ear_n     = clamp01((0.25 - ear_mean) / 0.12)
    switch_n  = clamp01(switch_count / 6.0)
    keys_n    = clamp01(1.0 - min(keys_rate / 2.0, 1.0))
    mouse_n   = clamp01(1.0 - min(mouse_rate / 800.0, 1.0))
    unrel_n   = 1.0 if unrelated else 0.0

    bad = (W["perclos"]*perclos_n +
           W["ear"]    *ear_n     +
           W["switch"] *switch_n  +
           W["keys"]   *keys_n    +
           W["mouse"]  *mouse_n   +
           W["unrel"]  *unrel_n)

    good = clamp01(1.0 - bad)
    return int(round(100.0 * good))
