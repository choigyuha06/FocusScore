import torch
import torch.nn as nn
class LSTMSmoother(nn.Module):
    def __init__(self,feat_dim:int=8,hidden:int=32):
        super().__init__()
        self.lstm=nn.LSTM(input_size=feat_dim,hidden_size=hidden,num_layers=1,batch_first=True)
        self.fc=nn.Linear(hidden,1)
        self.act=nn.Sigmoid()
    def forward(self,x):
        o,_=self.lstm(x)
        y=self.act(self.fc(o[:,-1,:]))
        return y.squeeze(-1)
def export_torchscript(model:nn.Module,feat_dim:int=8,seq_len:int=10,export_path:str="models/lstm_smoother.pt"):
    model.eval()
    ex=torch.randn(1,seq_len,feat_dim)
    traced=torch.jit.trace(model,ex)
    import os
    os.makedirs(os.path.dirname(export_path),exist_ok=True)
    traced.save(export_path)
