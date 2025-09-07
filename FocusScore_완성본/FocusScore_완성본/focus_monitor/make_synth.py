import csv, random, time
from pathlib import Path

def gen_row(lbl, t, win=10):
    if lbl==1:
        perclos   = max(0.0, random.gauss(0.08, 0.03))
        ear_mean  = max(0.05, random.gauss(0.27, 0.03))
        keys      = max(0, int(random.gauss(15, 5)))
        clicks    = max(0, int(random.gauss(3, 1)))
        mouse     = max(0.0, random.gauss(1200, 300))
        switch    = max(0, int(random.gauss(1, 1)))
        unrelated = 0
    else:
        perclos   = min(1.0, max(0.0, random.gauss(0.25, 0.08)))
        ear_mean  = max(0.05, random.gauss(0.20, 0.04))
        keys      = max(0, int(random.gauss(3, 2)))
        clicks    = max(0, int(random.gauss(1, 1)))
        mouse     = max(0.0, random.gauss(300, 200))
        switch    = max(0, int(random.gauss(5, 2)))
        unrelated = 1 if random.random()<0.5 else 0
    return {
        "t": t, "perclos": perclos, "ear_mean": ear_mean,
        "keys": keys, "clicks": clicks, "mouse_dist": mouse,
        "switch_count": switch, "unrelated": unrelated,
        "keys_rate": keys/win, "click_rate": clicks/win, "mouse_rate": mouse/win,
        "label": lbl
    }

def main(out="logs/labeled_features.csv", minutes=10, win=10):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    for i in range(int((minutes*60)/win)):
        lbl = 1 if i%2==0 else 0
        rows.append(gen_row(lbl, t0 + i*win, win))
    with open(out,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows: w.writerow(r)
    print(f"Wrote {len(rows)} rows to {out}")

if __name__ == "__main__":
    main()
