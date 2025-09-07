"""
Training pipeline:
1) Collect labeled CSV via train_labeling_tool.py
2) Calibrate baseline from the first N minutes segments marked as Focused (or overall if not enough)
3) Train GradientBoosting on personalized features
4) Optionally train LSTM smoother on sequences
"""
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset,DataLoader
from .config import cfg
from .personalization import UserBaseline,compute_baseline,save_baseline,personalize_features,load_baseline
from .features.aggregator import FeatureVector
from .model.gb_clf import GBFocusClassifier
from .model.lstm import LSTMSmoother, export_torchscript
def _to_vec(row)->FeatureVector:
    return FeatureVector(timestamp=row["t"],perclos=row["perclos"],ear_mean=row["ear_mean"],keys=int(row["keys"]),clicks=int(row["clicks"]),mouse_dist=float(row["mouse_dist"]),switch_count=int(row["switch_count"]),unrelated=int(row["unrelated"]),keys_rate=float(row["keys_rate"]),click_rate=float(row["click_rate"]),mouse_rate=float(row["mouse_rate"]))
def train_gb_and_baseline(csv_path:str,model_out:str="models/gb_focus.pkl",baseline_out:str="focus_monitor_user_profile.json"):
    df=pd.read_csv(csv_path)
    df=df.dropna()
    vecs=[_to_vec(r) for _,r in df.iterrows()]
    focused=df[df["label"]==1.0]
    if len(focused)>0:
        sample=focused
    else:
        sample=df
    sample=sample.sort_values("t")
    first_t=float(sample["t"].iloc[0]); horizon=cfg.personal.calibrate_minutes*60
    calib=sample[sample["t"]<=first_t+horizon]
    calib_vecs=[_to_vec(r) for _,r in calib.iterrows()] if len(calib)>0 else vecs[:min(100,len(vecs))]
    baseline=compute_baseline(calib_vecs)
    save_baseline(baseline,Path(baseline_out))
    X=[]; y=[]
    for v,(_,r) in zip(vecs,df.iterrows()):
        X.append(personalize_features(v,baseline))
        y.append(int(r["label"]))
    X=np.stack(X,axis=0); y=np.array(y)
    gb=GBFocusClassifier()
    gb.fit(X,y)
    gb.save(Path(model_out))
    print(f"Saved model to {model_out} and baseline to {baseline_out}")
def _seq_builder(X,y,seq_len:int=10):
    Xs=[]; ys=[]
    for i in range(len(X)-seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len-1])
    return np.stack(Xs),np.array(ys)
class SeqDS(Dataset):
    def __init__(self,X,y): self.X=torch.from_numpy(X).float(); self.y=torch.from_numpy(y).float()
    def __len__(self): return len(self.X)
    def __getitem__(self,i): return self.X[i],self.y[i]
def train_lstm(csv_path:str,baseline_path:str="focus_monitor_user_profile.json",out_path:str="models/lstm_smoother.pt",seq_len:int=10,epochs:int=5,bs:int=64,lr:float=1e-3):
    df=pd.read_csv(csv_path).dropna().sort_values("t")
    baseline=load_baseline(Path(baseline_path))
    if baseline is None:
        raise RuntimeError("Baseline not found. Run train_gb_and_baseline first.")
    vecs=[_to_vec(r) for _,r in df.iterrows()]
    X=np.stack([personalize_features(v,baseline) for v in vecs],axis=0)
    y=df["label"].astype(int).values
    Xs,ys=_seq_builder(X,y,seq_len=seq_len)
    ds=SeqDS(Xs,ys)
    dl=DataLoader(ds,batch_size=bs,shuffle=True)
    model=LSTMSmoother(feat_dim=X.shape[1])
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    bce=torch.nn.BCELoss()
    for ep in range(epochs):
        model.train()
        losses=[]
        for xb,yb in dl:
            opt.zero_grad()
            pred=model(xb)
            loss=bce(pred,yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"Epoch {ep+1}/{epochs} loss {np.mean(losses):.4f}")
    export_torchscript(model,feat_dim=X.shape[1],seq_len=seq_len,export_path=out_path)
    print(f"Exported TorchScript to {out_path}")
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv",type=str,required=True,help="Labeled CSV path")
    ap.add_argument("--mode",type=str,choices=["gb","lstm"],default="gb")
    args=ap.parse_args()
    if args.mode=="gb":
        train_gb_and_baseline(args.csv)
    else:
        train_lstm(args.csv)
