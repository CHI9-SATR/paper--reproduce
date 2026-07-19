"""
s2r_innovation1.py — 创新1: 生理定制化 Transformer (代谢周期PE + HH-Loss)
==========================================================================
在已验证的 Sim2Real(预训+微调) 框架下, 对比:
  Baseline : 朴素 Former (可学习位置编码) + MSE
  +PE      : 生理代谢周期位置编码(昼夜相位) + MSE           (消融位置编码)
  +HH      : 朴素 Former + HH-Loss(低/高血糖高权重)          (消融损失)
  Full     : 生理PE + HH-Loss                              (完整创新1)
指标: Ohio测试集 30min RMSE(mg/dL) 总体 / 低血糖样本(y<70) / 高血糖样本(y>180)。
关键: Full 应在总体、尤其低/高血糖样本上 < Baseline。
用法: py -u s2r_innovation1.py  (SMOKE=1 快速)
"""
import numpy as np, torch, torch.nn as nn, os, glob, json, time, warnings
warnings.filterwarnings("ignore"); import pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); SMOKE=os.environ.get("SMOKE","0")=="1"
H,F=12,6; NORM_C,NORM_S=120.0,60.0; DT=5/1440.0
def nz(x): return (x-NORM_C)/NORM_S
def dz(x): return x*NORM_S+NORM_C

def ohio(files):
    X,Y,A=[],[],[]
    for f in files:
        df=pd.read_csv(f); cb=df["cbg"].values.astype(float); ts=df["5minute_intervals_timestamp"].values.astype(float)
        miss=np.isnan(cb); run=[]
        for k in range(len(cb)):
            if miss[k]:
                if len(run)>=H+F:
                    for j in range(H,len(run)-F):
                        seg=[r[0] for r in run]; X.append(seg[j-H:j]); Y.append(seg[j:j+F]); A.append((run[j-1][1]%288)/288.0)
                run=[]
            else: run.append((cb[k],ts[k]))
        if len(run)>=H+F:
            for j in range(H,len(run)-F):
                seg=[r[0] for r in run]; X.append(seg[j-H:j]); Y.append(seg[j:j+F]); A.append((run[j-1][1]%288)/288.0)
    return np.array(X,np.float32),np.array(Y,np.float32),np.array(A,np.float32)

class Former(nn.Module):
    def __init__(s,physio=False,dm=64,nh=4,nl=2):
        super().__init__(); s.physio=physio; s.emb=nn.Linear(1,dm)
        if physio: s.circ=nn.Linear(2,dm)
        else: s.pos=nn.Parameter(torch.zeros(1,H,dm))
        s.tr=nn.TransformerEncoder(nn.TransformerEncoderLayer(dm,nh,dm*2,0.1,batch_first=True),nl)
        s.head=nn.Sequential(nn.Linear(dm,dm),nn.ReLU(),nn.Linear(dm,F))
    def forward(s,x,anchor):     # x:(B,H) norm ; anchor:(B,) tod-frac
        h=s.emb(x.unsqueeze(-1))
        if s.physio:
            off=(torch.arange(H,dtype=torch.float32)-(H-1))*DT
            tod=(anchor.unsqueeze(1)+off.unsqueeze(0))%1.0     # (B,H) per-step time-of-day
            circ=torch.stack([torch.sin(2*np.pi*tod),torch.cos(2*np.pi*tod)],-1)
            h=h+s.circ(circ)
        else: h=h+s.pos
        return s.head(s.tr(h).mean(1))

def hh_weight(y):   # y:(B,F) mg/dL -> weight
    w=torch.ones_like(y); w=w+2.0*(y<70).float()+1.0*(y>180).float(); return w

def train(model,X,Y,A,epochs,hh=False,lr=1e-3,bs=256,seed=0):
    torch.manual_seed(seed); Xt=torch.tensor(nz(X)); Yt=torch.tensor(nz(Y)); At=torch.tensor(A); Yr=torch.tensor(Y)
    opt=torch.optim.Adam(model.parameters(),lr); n=len(X)
    for ep in range(epochs):
        idx=torch.randperm(n)
        for i in range(0,n,bs):
            b=idx[i:i+bs]; opt.zero_grad(); p=model(Xt[b],At[b])
            if hh: loss=(hh_weight(Yr[b])*(p-Yt[b])**2).mean()
            else: loss=nn.functional.mse_loss(p,Yt[b])
            loss.backward(); opt.step()
    return model

def rmse(model,X,Y,A):
    model.eval()
    with torch.no_grad(): p=dz(model(torch.tensor(nz(X)),torch.tensor(A)).numpy())
    e=(p[:,5]-Y[:,5]); yt=Y[:,5]
    ov=float(np.sqrt(np.mean(e**2)))
    hy=float(np.sqrt(np.mean(e[yt<70]**2))) if (yt<70).sum()>5 else float('nan')
    hr=float(np.sqrt(np.mean(e[yt>180]**2))) if (yt>180).sum()>5 else float('nan')
    return ov,hy,hr

def main():
    trf=sorted(glob.glob(os.path.join(HERE,"ohio_raw","**","*-ws-training_processed.csv"),recursive=True))
    tef=sorted(glob.glob(os.path.join(HERE,"ohio_raw","**","*-ws-testing_processed.csv"),recursive=True))
    if SMOKE: trf,tef=trf[:3],tef[:3]
    Xtr,Ytr,Atr=ohio(trf); Xte,Yte,Ate=ohio(tef)
    simf="sim_windows_v2.npz" if os.path.exists(os.path.join(HERE,"sim_windows_v2.npz")) else "sim_windows_v2_smoke.npz"
    sd=np.load(os.path.join(HERE,simf)); Xs,Ys,As=sd["X"],sd["Y"],sd["TOD"]
    print(f"Ohio train {len(Xtr)} test {len(Xte)} | sim {len(Xs)} ({simf})",flush=True)
    print(f"test hypo(y<70) {(Yte[:,5]<70).sum()} hyper(y>180) {(Yte[:,5]>180).sum()}",flush=True)
    EPRE=2 if SMOKE else 8; EFT=6 if SMOKE else 20
    N=1000 if not SMOKE else 300   # 少样本代表性场景(最能体现Sim2Real价值)
    idx=np.random.RandomState(0).choice(len(Xtr),min(N,len(Xtr)),replace=False)
    xN,yN,aN=Xtr[idx],Ytr[idx],Atr[idx]
    configs=[("Baseline(naive+MSE)",False,False),("+PE(physio+MSE)",True,False),
             ("+HH(naive+HH)",False,True),("Full(physio+HH)",True,True)]
    print(f"\n=== Sim2Real finetune @ N={len(idx)} Ohio windows | 30min RMSE(mg/dL) ===",flush=True)
    print(f"{'config':22}{'overall':>9}{'hypo<70':>9}{'hyper>180':>10}",flush=True)
    res={}
    for name,phys,hh in configs:
        pre=Former(physio=phys); train(pre,Xs,Ys,As,EPRE,hh=hh)              # sim pretrain
        train(pre,xN,yN,aN,EFT,hh=hh)                                       # ohio finetune
        ov,hy,hr=rmse(pre,Xte,Yte,Ate); res[name]={"overall":ov,"hypo":hy,"hyper":hr}
        print(f"{name:22}{ov:>9.2f}{hy:>9.2f}{hr:>10.2f}",flush=True)
    json.dump(res,open(os.path.join(HERE,"innovation1_results.json"),"w"),indent=2)
    print("\nSaved innovation1_results.json",flush=True)
    print("创新1成立 IF: Full < Baseline (总体, 且低/高血糖样本改善更明显)。",flush=True)

if __name__=="__main__": main()
