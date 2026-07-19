"""
s2r_baselines.py — 预测器基线: Sim2Real 数据效率是否对 LSTM/TCN 也成立?
=====================================================================
三架构 (Transformer / LSTM / TCN) × 两队列 × scratch vs finetune, 多种子±CI。
若三架构在小N下 finetune 均显著 < scratch -> Sim2Real 效应架构无关(强化主张)。
用法: py -u s2r_baselines.py  (SMOKE=1)
"""
import numpy as np, torch, torch.nn as nn, os, glob, json, time, warnings
warnings.filterwarnings("ignore"); import pandas as pd
import s2r_final_eval as FE   # reuse ohio_wins, load_all, nz, dz, H, F, ci
HERE=os.path.dirname(os.path.abspath(__file__)); SMOKE=os.environ.get("SMOKE","0")=="1"
H,F=FE.H,FE.F

class Former(FE.Former): pass
class LSTMNet(nn.Module):
    def __init__(s,dm=64,nl=2):
        super().__init__(); s.lstm=nn.LSTM(1,dm,nl,batch_first=True,dropout=0.1)
        s.head=nn.Sequential(nn.Linear(dm,dm),nn.ReLU(),nn.Linear(dm,F))
    def forward(s,x): o,_=s.lstm(x.unsqueeze(-1)); return s.head(o[:,-1,:])
class TCNNet(nn.Module):
    def __init__(s,ch=64):
        super().__init__()
        def blk(i,o,d): return nn.Sequential(nn.Conv1d(i,o,3,padding=d,dilation=d),nn.ReLU())
        s.net=nn.Sequential(blk(1,ch,1),blk(ch,ch,2),blk(ch,ch,4)); s.head=nn.Sequential(nn.Linear(ch,ch),nn.ReLU(),nn.Linear(ch,F))
    def forward(s,x):
        h=s.net(x.unsqueeze(1))[:,:,:x.shape[1]]; return s.head(h.mean(-1))
ARCH={"Transformer":Former,"LSTM":LSTMNet,"TCN":TCNNet}

def fit(m,X,Y,ep,lr=1e-3,bs=256):
    Xt=torch.tensor(FE.nz(X));Yt=torch.tensor(FE.nz(Y));opt=torch.optim.Adam(m.parameters(),lr);n=len(X)
    for _ in range(ep):
        idx=torch.randperm(n)
        for i in range(0,n,bs):
            b=idx[i:i+bs];opt.zero_grad();nn.functional.mse_loss(m(Xt[b]),Yt[b]).backward();opt.step()
    return m
def rr(m,X,Y):
    m.eval()
    with torch.no_grad(): p=FE.dz(m(torch.tensor(FE.nz(X))).numpy())
    return float(np.sqrt(np.mean((p[:,5]-Y[:,5])**2)))

def main():
    D=FE.load_all(); Xs,Ys=D["sim"]
    SEEDS=[0,1] if SMOKE else [0,1,2]; Ns=[100,1000]
    EPRE=2 if SMOKE else 8; EFT=6 if SMOKE else 20; ESC=6 if SMOKE else 20
    cohorts={"Ohio":("ohio_tr","ohio_te"),"Manchester":("man_tr","man_te")}
    print(f"seeds={SEEDS} Ns={Ns} archs={list(ARCH)}",flush=True)
    acc={a:{c:{"scratch":{n:[] for n in Ns},"finetune":{n:[] for n in Ns}} for c in cohorts} for a in ARCH}
    for aname,Acls in ARCH.items():
        for seed in SEEDS:
            torch.manual_seed(seed); np.random.seed(seed); t0=time.time()
            pre=Acls(); fit(pre,Xs,Ys,EPRE); psd={k:v.clone() for k,v in pre.state_dict().items()}
            for c in cohorts:
                Xtr,Ytr=D[cohorts[c][0]]; Xte,Yte=D[cohorts[c][1]]
                for N in Ns:
                    idx=np.random.RandomState(seed*100+N).choice(len(Xtr),min(N,len(Xtr)),replace=False); xN,yN=Xtr[idx],Ytr[idx]
                    ms=Acls(); fit(ms,xN,yN,ESC); acc[aname][c]["scratch"][N].append(rr(ms,Xte,Yte))
                    mf=Acls(); mf.load_state_dict(psd); fit(mf,xN,yN,EFT); acc[aname][c]["finetune"][N].append(rr(mf,Xte,Yte))
            print(f"  {aname} seed{seed} [{time.time()-t0:.0f}s]",flush=True)
    out={}
    for aname in ARCH:
        print(f"\n===== {aname} | 30min RMSE mean±95%CI (K={len(SEEDS)}) =====",flush=True)
        out[aname]={}
        for c in cohorts:
            print(f"  {c}:",flush=True); out[aname][c]={}
            for N in Ns:
                sm,sc=FE.ci(acc[aname][c]["scratch"][N]); fm,fc=FE.ci(acc[aname][c]["finetune"][N]); g=(sm-fm)/sm*100
                print(f"    N={N:<5} scratch {sm:6.2f}±{sc:<4.2f}  finetune {fm:6.2f}±{fc:<4.2f}  gain {g:4.1f}%",flush=True)
                out[aname][c][N]={"scratch":[sm,sc],"finetune":[fm,fc],"gain":g,
                             "per_seed_scratch":acc[aname][c]["scratch"][N],
                             "per_seed_finetune":acc[aname][c]["finetune"][N]}
    json.dump(out,open(os.path.join(HERE,"baselines_results.json"),"w"),indent=2,default=list)
    print("\nSaved baselines_results.json",flush=True)

if __name__=="__main__": main()
