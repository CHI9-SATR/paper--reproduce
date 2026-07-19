"""
s2r_final_eval.py — 论文核心结果: 多种子 × 两队列(Ohio+Manchester) × 带95%CI
=================================================================================
朴素 Former (可学习位置编码, 丢弃代谢周期PE). 固定归一化(x-120)/60.
表1 数据效率: 每队列每N -> scratch vs finetune (mean±CI) + zeroshot + persistence。
表2 HH-Loss: 每队列 @N=1000 -> finetune-MSE vs finetune-HH, 总体/低血糖/高血糖 (mean±CI)。
每种子: 仿真预训1次(MSE, 两队列共享) -> zeroshot + 各N scratch/finetune。
用法: py -u s2r_final_eval.py  (SMOKE=1 快速)
"""
import numpy as np, torch, torch.nn as nn, os, glob, json, time, warnings
warnings.filterwarnings("ignore"); import pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); SMOKE=os.environ.get("SMOKE","0")=="1"
H,F=12,6; C,S=120.0,60.0
def nz(x): return (x-C)/S
def dz(x): return x*S+C

# ---------- data ----------
def ohio_wins(files):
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

def load_all():
    D={}
    trf=sorted(glob.glob(os.path.join(HERE,"ohio_raw","**","*-ws-training_processed.csv"),recursive=True))
    tef=sorted(glob.glob(os.path.join(HERE,"ohio_raw","**","*-ws-testing_processed.csv"),recursive=True))
    if SMOKE: trf,tef=trf[:3],tef[:3]
    D["ohio_tr"]=ohio_wins(trf); D["ohio_te"]=ohio_wins(tef)
    # Manchester: participant hold-out split (last 5 = test)
    m=np.load(os.path.join(HERE,"manchester_windows.npz"),allow_pickle=True)
    Xm,Ym,PID=m["X"],m["Y"],m["PID"]; pids=sorted(set(PID.tolist()))
    if SMOKE: pids=pids[:6]
    tepid=set(pids[-3:] if SMOKE else pids[-5:]); trpid=set(pids)-tepid
    trm=np.isin(PID,list(trpid)); tem=np.isin(PID,list(tepid))
    D["man_tr"]=(Xm[trm],Ym[trm]); D["man_te"]=(Xm[tem],Ym[tem])
    sd=np.load(os.path.join(HERE,"sim_windows_v2.npz")); D["sim"]=(sd["X"],sd["Y"])
    return D

class Former(nn.Module):
    def __init__(s,dm=64,nh=4,nl=2):
        super().__init__(); s.emb=nn.Linear(1,dm); s.pos=nn.Parameter(torch.zeros(1,H,dm))
        s.tr=nn.TransformerEncoder(nn.TransformerEncoderLayer(dm,nh,dm*2,0.1,batch_first=True),nl)
        s.head=nn.Sequential(nn.Linear(dm,dm),nn.ReLU(),nn.Linear(dm,F))
    def forward(s,x): return s.head(s.tr(s.emb(x.unsqueeze(-1))+s.pos).mean(1))
def hhw(y): return 1.0+2.0*(y<70).float()+1.0*(y>180).float()
def fit(m,X,Y,ep,hh=False,lr=1e-3,bs=256):
    Xt=torch.tensor(nz(X));Yt=torch.tensor(nz(Y));Yr=torch.tensor(Y);opt=torch.optim.Adam(m.parameters(),lr);n=len(X)
    for _ in range(ep):
        idx=torch.randperm(n)
        for i in range(0,n,bs):
            b=idx[i:i+bs];opt.zero_grad();p=m(Xt[b])
            loss=(hhw(Yr[b])*(p-Yt[b])**2).mean() if hh else nn.functional.mse_loss(p,Yt[b])
            loss.backward();opt.step()
    return m
def rr(m,X,Y):
    m.eval()
    with torch.no_grad(): p=dz(m(torch.tensor(nz(X))).numpy())
    e=p[:,5]-Y[:,5];yt=Y[:,5]
    ov=float(np.sqrt(np.mean(e**2)))
    hy=float(np.sqrt(np.mean(e[yt<70]**2))) if (yt<70).sum()>10 else float('nan')
    hr=float(np.sqrt(np.mean(e[yt>180]**2))) if (yt>180).sum()>10 else float('nan')
    return ov,hy,hr

TC={4:2.776,9:2.262}
def ci(a):
    a=np.array(a); mu=a.mean(); k=len(a); c=TC.get(k-1,2.3)*a.std(ddof=1)/np.sqrt(k) if k>1 else 0
    return mu,c

def main():
    D=load_all()
    Xs,Ys=D["sim"]; SEEDS=[0,1] if SMOKE else [0,1,2,3,4]
    Ns=[100,1000] if SMOKE else [100,300,1000,3000]
    EPRE=2 if SMOKE else 8; EFT=6 if SMOKE else 20; ESC=6 if SMOKE else 20
    cohorts={"Ohio":("ohio_tr","ohio_te"),"Manchester":("man_tr","man_te")}
    print(f"seeds={SEEDS} Ns={Ns}",flush=True)
    for c in cohorts:
        print(f"  {c}: train {len(D[cohorts[c][0]][0])}  test {len(D[cohorts[c][1]][0])}",flush=True)
    acc={c:{"zeroshot":[],"persist":None,"scratch":{n:[] for n in Ns},"finetune":{n:[] for n in Ns},
            "hh_mse":[],"hh_hh":[]} for c in cohorts}
    for c in cohorts:
        Xte,Yte=D[cohorts[c][1]]; acc[c]["persist"]=float(np.sqrt(np.mean((Xte[:,-1]-Yte[:,5])**2)))
    for si,seed in enumerate(SEEDS):
        torch.manual_seed(seed); np.random.seed(seed); t0=time.time()
        pre=Former(); fit(pre,Xs,Ys,EPRE); pre_sd={k:v.clone() for k,v in pre.state_dict().items()}
        for c in cohorts:
            Xtr,Ytr=D[cohorts[c][0]]; Xte,Yte=D[cohorts[c][1]]
            acc[c]["zeroshot"].append(rr(pre,Xte,Yte)[0])
            for N in Ns:
                idx=np.random.RandomState(seed*100+N).choice(len(Xtr),min(N,len(Xtr)),replace=False)
                xN,yN=Xtr[idx],Ytr[idx]
                ms=Former(); fit(ms,xN,yN,ESC); acc[c]["scratch"][N].append(rr(ms,Xte,Yte)[0])
                mf=Former(); mf.load_state_dict(pre_sd); fit(mf,xN,yN,EFT); acc[c]["finetune"][N].append(rr(mf,Xte,Yte)[0])
            # HH-Loss @ N=1000
            idx=np.random.RandomState(seed*100+999).choice(len(Xtr),min(1000,len(Xtr)),replace=False); xN,yN=Xtr[idx],Ytr[idx]
            mm=Former(); mm.load_state_dict(pre_sd); fit(mm,xN,yN,EFT,hh=False); acc[c]["hh_mse"].append(rr(mm,Xte,Yte))
            mh=Former(); mh.load_state_dict(pre_sd); fit(mh,xN,yN,EFT,hh=True); acc[c]["hh_hh"].append(rr(mh,Xte,Yte))
        print(f"  seed {seed} done [{time.time()-t0:.0f}s]",flush=True)
    # report
    out={}
    for c in cohorts:
        print(f"\n===== {c} | 30min RMSE mean±95%CI (K={len(SEEDS)}) =====",flush=True)
        print(f"persistence={acc[c]['persist']:.2f} | zeroshot={ci(acc[c]['zeroshot'])[0]:.2f}±{ci(acc[c]['zeroshot'])[1]:.2f}",flush=True)
        print(f"{'N':>6} {'scratch':>14} {'finetune':>14} {'gain%':>7}",flush=True)
        rows={}
        for N in Ns:
            sm,sc=ci(acc[c]["scratch"][N]); fm,fc=ci(acc[c]["finetune"][N]); g=(sm-fm)/sm*100
            print(f"{N:>6} {sm:>7.2f}±{sc:<5.2f} {fm:>7.2f}±{fc:<5.2f} {g:>6.1f}%",flush=True)
            rows[N]={"scratch":[sm,sc],"finetune":[fm,fc],"gain":g}
        mse=np.array(acc[c]["hh_mse"]); hh=np.array(acc[c]["hh_hh"])  # (K,3) ov/hy/hr
        print(f"HH-Loss @N=1000 (overall/hypo<70/hyper>180):",flush=True)
        for lbl,arr in [("finetune-MSE",mse),("finetune-HH",hh)]:
            print(f"  {lbl:14} "+" ".join(f"{ci(arr[:,j])[0]:.2f}±{ci(arr[:,j])[1]:.2f}" for j in range(3)),flush=True)
        out[c]={"persist":acc[c]["persist"],"zeroshot":ci(acc[c]["zeroshot"]),"data_eff":rows,
                "hh_mse":[ci(mse[:,j]) for j in range(3)],"hh_hh":[ci(hh[:,j]) for j in range(3)],
                "per_seed":{"zeroshot":acc[c]["zeroshot"],
                            "scratch":{str(n):acc[c]["scratch"][n] for n in Ns},
                            "finetune":{str(n):acc[c]["finetune"][n] for n in Ns},
                            "hh_mse_raw":mse.tolist() if len(mse)>0 else [], "hh_hh_raw":hh.tolist() if len(hh)>0 else []}}
    json.dump(out,open(os.path.join(HERE,"final_eval_results.json"),"w"),indent=2,default=list)
    print("\nSaved final_eval_results.json",flush=True)

if __name__=="__main__": main()
