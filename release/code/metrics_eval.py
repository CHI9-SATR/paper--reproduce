"""
metrics_eval.py — 多时程(15/30/60min) + MAE + Clarke EGA 临床指标
==================================================================
F=12(60min预测). Sim2Real: sim_h12预训 + 队列N=1000微调, K=3, 两队列。
报 15/30/60min 的 RMSE/MAE(±CI) + Clarke EGA A%/(A+B)% 临床可接受率。
用法: py -u metrics_eval.py (SMOKE=1)
"""
import numpy as np, torch, torch.nn as nn, os, glob, json, time, warnings
warnings.filterwarnings("ignore"); import pandas as pd
import prep_manchester as PM
HERE=os.path.dirname(os.path.abspath(__file__)); SMOKE=os.environ.get("SMOKE","0")=="1"
H,F=12,12; C,S=120.0,60.0; HOR={"15min":2,"30min":5,"60min":11}
def nz(x): return (x-C)/S
def dz(x): return x*S+C

def clarke_AB(ref,pred):
    r=np.asarray(ref,float); p=np.asarray(pred,float); z=np.full(len(r),'B',dtype='<U1')
    D=((r>=240)&(p>=70)&(p<=180))|((r<=70)&(p>=70)&(p<=180))|((r>=70)&(r<=180)&(p>=180))|((r>=180)&(p>=70)&(p<=180))
    Cc=(((r>=70)&(r<=290)&(p>=r+110))|((r>=130)&(r<=180)&(p<=1.4*r-182)))
    E=((r>=180)&(p<=70))|((r<=70)&(p>=180))
    A=((r<=70)&(p<=70))|((p<=1.2*r)&(p>=0.8*r))
    z[D]='D'; z[Cc]='C'; z[E]='E'; z[A]='A'
    return float(np.mean(z=='A')*100), float(np.mean((z=='A')|(z=='B'))*100)

def ohio12(files):
    X,Y=[],[]
    for f in files:
        cb=pd.read_csv(f)["cbg"].values.astype(float); miss=np.isnan(cb); run=[]
        for k in range(len(cb)):
            if miss[k]:
                if len(run)>=H+F:
                    for j in range(H,len(run)-F): X.append(run[j-H:j]); Y.append(run[j:j+F])
                run=[]
            else: run.append(cb[k])
        if len(run)>=H+F:
            for j in range(H,len(run)-F): X.append(run[j-H:j]); Y.append(run[j:j+F])
    return np.array(X,np.float32),np.array(Y,np.float32)

def man12(pids):
    X,Y=[],[]
    fs=sorted(glob.glob(os.path.join(HERE,"manchester_raw","**","UoMGlucose*.csv"),recursive=True))
    for f in fs:
        pid=os.path.basename(f).replace("UoMGlucose","").replace(".csv","")
        if pid not in pids: continue
        s=PM.load(f); v=s.values; miss=np.isnan(v); run=[]
        for k in range(len(v)):
            if miss[k]:
                if len(run)>=H+F:
                    for j in range(H,len(run)-F): X.append(run[j-H:j]); Y.append(run[j:j+F])
                run=[]
            else: run.append(v[k])
        if len(run)>=H+F:
            for j in range(H,len(run)-F): X.append(run[j-H:j]); Y.append(run[j:j+F])
    return np.array(X,np.float32),np.array(Y,np.float32)

class Former(nn.Module):
    def __init__(s,dm=64,nh=4,nl=2):
        super().__init__(); s.emb=nn.Linear(1,dm); s.pos=nn.Parameter(torch.zeros(1,H,dm))
        s.tr=nn.TransformerEncoder(nn.TransformerEncoderLayer(dm,nh,dm*2,0.1,batch_first=True),nl)
        s.head=nn.Sequential(nn.Linear(dm,dm),nn.ReLU(),nn.Linear(dm,F))
    def forward(s,x): return s.head(s.tr(s.emb(x.unsqueeze(-1))+s.pos).mean(1))
def fit(m,X,Y,ep,lr=1e-3,bs=256):
    Xt=torch.tensor(nz(X));Yt=torch.tensor(nz(Y));opt=torch.optim.Adam(m.parameters(),lr);n=len(X)
    for _ in range(ep):
        idx=torch.randperm(n)
        for i in range(0,n,bs):
            b=idx[i:i+bs];opt.zero_grad();nn.functional.mse_loss(m(Xt[b]),Yt[b]).backward();opt.step()
    return m
def ci(a): a=np.array(a); k=len(a); c={2:4.303,4:2.776}.get(k-1,2.3)*a.std(ddof=1)/np.sqrt(k) if k>1 else 0; return float(a.mean()),float(c)

def main():
    sd=np.load(os.path.join(HERE,"sim_windows_h12.npz")); Xs,Ys=sd["X"],sd["Y"]
    trf=sorted(glob.glob(os.path.join(HERE,"ohio_raw","**","*-ws-training_processed.csv"),recursive=True))
    tef=sorted(glob.glob(os.path.join(HERE,"ohio_raw","**","*-ws-testing_processed.csv"),recursive=True))
    if SMOKE: trf,tef=trf[:3],tef[:3]
    Xo_tr,Yo_tr=ohio12(trf); Xo_te,Yo_te=ohio12(tef)
    mpz=np.load(os.path.join(HERE,"manchester_windows.npz"),allow_pickle=True); allp=sorted(set(mpz["PID"].tolist()))
    if SMOKE: allp=allp[:6]
    te_m=set(allp[-3:] if SMOKE else allp[-5:]); tr_m=set(allp)-te_m
    Xm_tr,Ym_tr=man12(tr_m); Xm_te,Ym_te=man12(te_m)
    coh={"Ohio":(Xo_tr,Yo_tr,Xo_te,Yo_te),"Manchester":(Xm_tr,Ym_tr,Xm_te,Ym_te)}
    print(f"sim {len(Xs)} | Ohio tr{len(Xo_tr)} te{len(Xo_te)} | Manch tr{len(Xm_tr)} te{len(Xm_te)}",flush=True)
    SEEDS=[0,1] if SMOKE else [0,1,2]; EPRE=2 if SMOKE else 8; EFT=6 if SMOKE else 20; N=1000
    res={c:{h:{"rmse":[],"mae":[]} for h in HOR} for c in coh}
    res_cl={c:{h:{"A":[],"AB":[]} for h in ["30min","60min"]} for c in coh}
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed); pre=Former(); fit(pre,Xs,Ys,EPRE); psd=pre.state_dict()
        for c,(Xtr,Ytr,Xte,Yte) in coh.items():
            idx=np.random.RandomState(seed*100+N).choice(len(Xtr),min(N,len(Xtr)),replace=False)
            m=Former(); m.load_state_dict(psd); fit(m,Xtr[idx],Ytr[idx],EFT); m.eval()
            with torch.no_grad(): P=dz(m(torch.tensor(nz(Xte))).numpy())
            for h,hi in HOR.items():
                e=P[:,hi]-Yte[:,hi]; res[c][h]["rmse"].append(np.sqrt(np.mean(e**2))); res[c][h]["mae"].append(np.mean(np.abs(e)))
            for h in ["30min","60min"]:
                a,ab=clarke_AB(Yte[:,HOR[h]],P[:,HOR[h]]); res_cl[c][h]["A"].append(a); res_cl[c][h]["AB"].append(ab)
        print(f"  seed{seed} done",flush=True)
    out={}
    for c in coh:
        print(f"\n===== {c} (K={len(SEEDS)}) =====",flush=True); out[c]={}
        print(f"{'horizon':8}{'RMSE':>13}{'MAE':>13}{'ClarkeA%':>12}{'A+B%':>10}",flush=True)
        for h in HOR:
            rm,rc=ci(res[c][h]["rmse"]); mm,mc=ci(res[c][h]["mae"])
            cl=res_cl[c].get(h)
            if cl: am,ac=ci(cl["A"]); abm,abc=ci(cl["AB"]); cls=f"{am:>7.1f}±{ac:<3.1f}{abm:>7.1f}±{abc:<3.1f}"
            else: cls=f"{'-':>12}{'-':>10}"
            print(f"{h:8}{rm:>7.2f}±{rc:<5.2f}{mm:>7.2f}±{mc:<5.2f}{cls}",flush=True)
            out[c][h]={"rmse":[rm,rc],"mae":[mm,mc],"clarke":({"A":ci(cl["A"]),"AB":ci(cl["AB"])} if cl else None),"per_seed_rmse":[float(x) for x in res[c][h]["rmse"]],"per_seed_mae":[float(x) for x in res[c][h]["mae"]]}
    json.dump(out,open(os.path.join(HERE,"metrics_results.json"),"w"),indent=2,default=list)
    print("\nSaved metrics_results.json",flush=True)
if __name__=="__main__": main()
