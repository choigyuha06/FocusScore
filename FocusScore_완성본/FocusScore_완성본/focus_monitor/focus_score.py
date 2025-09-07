import time
import numpy as np
from collections import deque
from pathlib import Path
from .personalization import personalize_features,load_baseline
from .model.gb_clf import GBFocusClassifier
import torch
class FocusEngine:
    def __init__(self,gb_path:Path,baseline_path:Path,lstm_torchscript_path:Path=None,seq_len:int=10,feat_dim:int=7):
        self.gb=GBFocusClassifier().load(gb_path)
        self.baseline=load_baseline(baseline_path)
        if self.baseline is None:
            raise RuntimeError("Baseline not found. Run calibration first.")
        self.seq_len=seq_len
        self.buf=deque(maxlen=seq_len)
        self.feat_dim=feat_dim
        self.device="cpu"
        self.lstm=None
        if lstm_torchscript_path and Path(lstm_torchscript_path).exists():
            self.lstm=torch.jit.load(lstm_torchscript_path).to(self.device)
    def update(self,personal_feat:np.ndarray)->dict:
        self.buf.append(personal_feat.astype(np.float32))
        X=np.stack(list(self.buf),axis=0)[-1:,:]
        p_focus=float(self.gb.predict_proba(X)[0])
        if self.lstm and len(self.buf)>=self.seq_len:
            seq=np.stack(list(self.buf),axis=0)[None,...]
            seq_t=torch.from_numpy(seq).float().to(self.device)
            p_seq=float(self.lstm(seq_t).detach().cpu().item())
            p_final=0.5*p_focus+0.5*p_seq
        else:
            p_final=p_focus
        focus_score=int(np.clip(100.0*p_final,0,100))
        state="Focused" if focus_score>=60 else ("Distracted" if focus_score>=40 else "Highly Distracted")
        return {"t":time.time(),"p_focus":p_final,"focus_score":focus_score,"state":state}
