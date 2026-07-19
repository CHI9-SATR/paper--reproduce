"""
s2r_derisk.py — Sim2Real 去风险: 仿真预训练能否降低真实(Ohio)数据需求?
=====================================================================
朴素 Transformer 预测 (12 CGM hist -> 6 fut, 30min). 固定归一化(x-120)/60.
三设置 × Ohio训练样本量N:
  scratch(N)  : 仅用 N 个 Ohio 窗口从头训
  zeroshot    : 仅仿真预训, 直接测 Ohio (不微调)
  finetune(N) : 仿真预训 + N 个 Ohio 窗口微调
指标: Ohio 测试集 30min RMSE (mg/dL). 关键: 小N下 finetune 是否 << scratch。
用法: py -u s2r_derisk.py  (SMOKE=1 快速)
"""
import numpy as np, torch, torch.nn as nn, os, glob, json, time, warnings
warnings.filterwarnings("ignore")
import pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__))
SMOKE=os.environ.get("SMOKE","0")=="1"
H,F=12,6; NORM_C,NORM_S=120.0,60.0
def nz(x): return (x-NORM_C)/NORM_S
def dz(x): return x*NORM_S+NORM_C

def ohio_windows(files):
    X,Y=[],[]
    for f in files:
        cb=pd.read_csv(f)["cbg"].values.astype(float)
        miss=np.isnan(cb); i=0; n=len(cb)
        # contiguous runs
        run=[]
        for k in range(n):
            if miss[k]:
                if len(run)>=H+F:
                    r=np.array(run)
                    for j in range(H,len(r)-F): X.append(r[j-H:j]); Y.append(r[j:j+F])
                run=[]
            else: run.append(cb[k])
        if len(run)>=H+F:
            r=np.array(run)
            for j in range(H,len(r)-F): X.append(r[j-H:j]); Y.append(r[j:j+F])
    return np.array(X,dtype=np.float32), np.array(Y,dtype=np.float32)

class Former(nn.Module):
    def __init__(s,dm=64,nh=4,nl=2):
        super().__init__()
        s.emb=nn.Linear(1,dm); s.pos=nn.Parameter(torch.zeros(1,H,dm))
        enc=nn.TransformerEncoderLayer(dm,nh,dm*2,0.1,batch_first=True)
        s.tr=nn.TransformerEncoder(enc,nl); s.head=nn.Sequential(nn.Linear(dm,dm),nn.ReLU(),nn.Linear(dm,F))
    def forward(s,x):           # x:(B,H) normalized
        h=s.emb(x.unsqueeze(-1))+s.pos; h=s.tr(h); return s.head(h.mean(1))

def train(model,X,Y,epochs,lr=1e-3,bs=256,seed=0):
    torch.manual_seed(seed)
    Xt=torch.tensor(nz(X)); Yt=torch.tensor(nz(Y)); opt=torch.optim.Adam(model.parameters(),lr)
    n=len(X)
    for ep in range(epochs):
        idx=torch.randperm(n)
        for i in range(0,n,bs):
            b=idx[i:i+bs]; opt.zero_grad()
            nn.functional.mse_loss(model(Xt[b]),Yt[b]).backward(); opt.step()
    return model

def rmse30(model,X,Y):
    model.eval()
    with torch.no_grad(): p=dz(model(torch.tensor(nz(X))).numpy())
    return float(np.sqrt(np.mean((p[:,5]-Y[:,5])**2)))   # 30-min (6th step)

def main():
    trf=sorted(glob.glob(os.path.join(HERE,"ohio_raw","**","*-ws-training_processed.csv"),recursive=True))
    tef=sorted(glob.glob(os.path.join(HERE,"ohio_raw","**","*-ws-testing_processed.csv"),recursive=True))
    if SMOKE: trf,tef=trf[:2],tef[:2]
    print(f"Ohio train files {len(trf)} test files {len(tef)}",flush=True)
    Xtr,Ytr=ohio_windows(trf); Xte,Yte=ohio_windows(tef)
    print(f"Ohio windows: train {len(Xtr)}  test {len(Xte)}",flush=True)
    simf="sim_windows.npz" if os.path.exists(os.path.join(HERE,"sim_windows.npz")) else "sim_windows_smoke.npz"
    sd=np.load(os.path.join(HERE,simf)); Xs,Ys=sd["X"],sd["Y"]
    print(f"sim pretrain windows: {len(Xs)} ({simf})",flush=True)
    EPRE=2 if SMOKE else 8; EFT=6 if SMOKE else 20; ESC=6 if SMOKE else 20
    fracs=[200,2000] if SMOKE else [100,300,1000,3000,10000,len(Xtr)]
    # baseline predictors
    persist=float(np.sqrt(np.mean((Xte[:,-1]-Yte[:,5])**2)))   # persistence (last value)
    print(f"\n[baseline] persistence(last-value) 30min RMSE = {persist:.2f} mg/dL",flush=True)
    # pretrain
    t0=time.time(); pre=Former(); train(pre,Xs,Ys,EPRE); torch.save(pre.state_dict(),os.path.join(HERE,"pretrained.pt"))
    zs=rmse30(pre,Xte,Yte); print(f"[zeroshot] sim-pretrain -> Ohio (no finetune) RMSE = {zs:.2f} mg/dL  [{time.time()-t0:.0f}s]",flush=True)
    print(f"\n{'N_ohio':>8} {'scratch':>10} {'finetune':>10} {'gain%':>7}",flush=True)
    rows={}
    for N in fracs:
        N=min(N,len(Xtr)); idx=np.random.RandomState(0).choice(len(Xtr),N,replace=False)
        xN,yN=Xtr[idx],Ytr[idx]
        m1=Former(); train(m1,xN,yN,ESC); r_sc=rmse30(m1,Xte,Yte)
        m2=Former(); m2.load_state_dict(torch.load(os.path.join(HERE,"pretrained.pt"))); train(m2,xN,yN,EFT); r_ft=rmse30(m2,Xte,Yte)
        gain=(r_sc-r_ft)/r_sc*100
        rows[N]={"scratch":r_sc,"finetune":r_ft,"gain_pct":gain}
        print(f"{N:>8} {r_sc:>10.2f} {r_ft:>10.2f} {gain:>6.1f}%",flush=True)
    json.dump({"persistence":persist,"zeroshot":zs,"rows":rows},open(os.path.join(HERE,"s2r_results.json"),"w"),indent=2)
    print("\nSaved s2r_results.json",flush=True)
    print("信号成立 IF: 小N下 finetune 明显 < scratch (gain>0 且随N减小而增大)。",flush=True)

if __name__=="__main__": main()
