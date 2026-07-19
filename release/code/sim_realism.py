"""
sim_realism.py — ③ 仿真真实化增强: 从Ohio估CGM噪声, 叠加到仿真, 看能否改善迁移
================================================================================
诊断: sim 噪声std~0.7, 真实~1.6-2.4. 给仿真注入域随机化AR(1)噪声(覆盖真实范围)。
对比: 原始仿真预训 vs 真实化仿真预训 -> zeroshot + finetune@低N, 两队列, 多种子±CI。
成 IF: aug 的 zeroshot/低N RMSE < raw (域偏移缩小)。
"""
import numpy as np, torch, torch.nn as nn, os, glob, json, time, warnings
warnings.filterwarnings("ignore"); import pandas as pd
import s2r_final_eval as FE
HERE=os.path.dirname(os.path.abspath(__file__)); SMOKE=os.environ.get("SMOKE","0")=="1"
H,F=FE.H,FE.F

def est_ohio_noise():
    res=[]
    for f in glob.glob(os.path.join(HERE,"ohio_raw","**","*-ws-training_processed.csv"),recursive=True):
        cb=pd.read_csv(f)["cbg"].values.astype(float); cb=cb[~np.isnan(cb)]
        if len(cb)<50: continue
        sm=np.convolve(cb,np.ones(3)/3,mode='same'); r=(cb-sm)[1:-1]; res.append(r)
    r=np.concatenate(res); ac1=np.corrcoef(r[:-1],r[1:])[0,1]
    return float(r.std()), float(ac1)

def augment(X, seed, lo=1.0, hi=3.0):
    """给每个窗叠加 AR(1) 噪声, 每窗std在[lo,hi]随机(域随机化), 匹配真实自相关."""
    rng=np.random.RandomState(seed); Xa=X.copy()
    for i in range(len(X)):
        s=rng.uniform(lo,hi); n=np.zeros(X.shape[1]); e=rng.randn(X.shape[1])
        n[0]=e[0]
        for t in range(1,len(n)): n[t]=AC*n[t-1]+e[t]
        n=n/ (n.std()+1e-6) * s
        Xa[i]=X[i]+n
    return Xa.astype(np.float32)

AC=0.0  # set after estimation

def main():
    global AC
    nstd,ac=est_ohio_noise(); AC=max(0.0,min(0.9,ac))
    print(f"Ohio CGM 短时噪声: std={nstd:.2f} lag1-autocorr={ac:.2f} -> AR系数用{AC:.2f}",flush=True)
    D=FE.load_all(); Xs,Ys=D["sim"]
    SEEDS=[0,1] if SMOKE else [0,1,2]; Ns=[100,300]
    EPRE=2 if SMOKE else 8; EFT=6 if SMOKE else 20
    cohorts={"Ohio":("ohio_tr","ohio_te"),"Manchester":("man_tr","man_te")}
    variants={"raw-sim":Xs}  # aug built per-seed (noise随机)
    acc={v:{c:{"zeroshot":[],**{f"ft{n}":[] for n in Ns}} for c in cohorts} for v in ["raw-sim","aug-sim"]}
    for seed in SEEDS:
        Xa=augment(Xs,seed)   # 真实化增强的仿真输入(Y不动:预测真实趋势)
        for vname,Xin in [("raw-sim",Xs),("aug-sim",Xa)]:
            torch.manual_seed(seed); np.random.seed(seed); t0=time.time()
            pre=FE.Former(); FE.fit(pre,Xin,Ys,EPRE); psd={k:v.clone() for k,v in pre.state_dict().items()}
            for c in cohorts:
                Xtr,Ytr=D[cohorts[c][0]]; Xte,Yte=D[cohorts[c][1]]
                acc[vname][c]["zeroshot"].append(FE.rr(pre,Xte,Yte)[0])
                for N in Ns:
                    idx=np.random.RandomState(seed*100+N).choice(len(Xtr),min(N,len(Xtr)),replace=False)
                    mf=FE.Former(); mf.load_state_dict(psd); FE.fit(mf,Xtr[idx],Ytr[idx],EFT)
                    r=FE.rr(mf,Xte,Yte); acc[vname][c][f"ft{N}"].append(r[0] if isinstance(r,tuple) else r)
            print(f"  seed{seed} {vname} [{time.time()-t0:.0f}s]",flush=True)
    out={}
    for c in cohorts:
        print(f"\n===== {c} | 30min RMSE mean±95%CI =====",flush=True)
        print(f"{'setting':10}{'raw-sim':>16}{'aug-sim':>16}",flush=True); out[c]={}
        for key in ["zeroshot"]+[f"ft{n}" for n in Ns]:
            rm,rc=FE.ci(acc["raw-sim"][c][key]); am, acc_=FE.ci(acc["aug-sim"][c][key])
            print(f"{key:10}{rm:>8.2f}±{rc:<6.2f}{am:>8.2f}±{acc_:<6.2f} {'<-aug更好' if am<rm else ''}",flush=True)
            out[c][key]={"raw":[rm,rc],"aug":[am,acc_],
                         "per_seed_raw":acc["raw-sim"][c][key],
                         "per_seed_aug":acc["aug-sim"][c][key]}
    json.dump({"ohio_noise_std":nstd,"ar":AC,"results":out},open(os.path.join(HERE,"realism_results.json"),"w"),indent=2,default=list)
    print("\nSaved realism_results.json",flush=True)

if __name__=="__main__": main()
