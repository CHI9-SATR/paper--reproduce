"""
bootstrap_eval.py — per-patient bootstrap 加固: finetune vs scratch @N=1000 是否稳健(非单患者驱动)
=================================================================================================
3种子集成预测 -> 逐测试患者 30min RMSE -> 对患者 bootstrap(B=2000) 配对差(scratch-finetune) 95%CI。
CI 全 >0 => finetune 在患者层面稳健优于 scratch。
"""
import numpy as np, torch, torch.nn as nn, os, glob, json, time, warnings
warnings.filterwarnings("ignore"); import pandas as pd
import s2r_final_eval as FE
HERE=os.path.dirname(os.path.abspath(__file__)); SMOKE=os.environ.get("SMOKE","0")=="1"
H,F=FE.H,FE.F; N=1000; SEEDS=[0,1] if SMOKE else [0,1,2]; B=2000
EPRE=2 if SMOKE else 8; EFT=6 if SMOKE else 20; ESC=6 if SMOKE else 20

def ohio_per_patient(test=True):
    pat={}
    tag="testing" if test else "training"
    for f in sorted(glob.glob(os.path.join(HERE,"ohio_raw","**",f"*-ws-{tag}_processed.csv"),recursive=True)):
        pid=os.path.basename(f).split("-")[0]; X,Y=FE.ohio_wins([f])
        if len(X): pat[pid]=(X,Y)
    return pat
def man_per_patient(test_pids):
    m=np.load(os.path.join(HERE,"manchester_windows.npz"),allow_pickle=True); X,Y,PID=m["X"],m["Y"],m["PID"]
    pat={}
    for p in test_pids:
        mask=PID==p; pat[p]=(X[mask],Y[mask])
    return pat

def preds_ensemble(models,X):
    ps=[]
    for m in models:
        m.eval()
        with torch.no_grad(): ps.append(FE.dz(m(torch.tensor(FE.nz(X))).numpy()))
    return np.mean(ps,0)

def main():
    D=FE.load_all()
    sd=np.load(os.path.join(HERE,"sim_windows_v3.npz")); Xs,Ys=sd["X"],sd["Y"]
    # train pools
    Xtr_o,Ytr_o=D["ohio_tr"]; Xtr_m,Ytr_m=D["man_tr"]
    # per-patient test
    m=np.load(os.path.join(HERE,"manchester_windows.npz"),allow_pickle=True); pids=sorted(set(m["PID"].tolist()))
    te_m=pids[-3:] if SMOKE else pids[-5:]
    cohorts={"Ohio":(ohio_per_patient(True), Xtr_o,Ytr_o),"Manchester":(man_per_patient(te_m),Xtr_m,Ytr_m)}
    if SMOKE:
        for c in cohorts:
            k=list(cohorts[c][0])[:3]; cohorts[c]=({kk:cohorts[c][0][kk] for kk in k},cohorts[c][1],cohorts[c][2])
    print(f"seeds={SEEDS} N={N} B={B}",flush=True)
    # train ensembles
    pre=[];
    for s in SEEDS:
        torch.manual_seed(s); mm=FE.Former(); FE.fit(mm,Xs,Ys,EPRE); pre.append(mm)
        print(f"  pretrained seed{s}",flush=True)
    out={}
    for c,(patd,Xtr,Ytr) in cohorts.items():
        sc_models=[]; ft_models=[]
        for si,s in enumerate(SEEDS):
            idx=np.random.RandomState(s*100+N).choice(len(Xtr),min(N,len(Xtr)),replace=False); xN,yN=Xtr[idx],Ytr[idx]
            torch.manual_seed(s); ms=FE.Former(); FE.fit(ms,xN,yN,ESC); sc_models.append(ms)
            mf=FE.Former(); mf.load_state_dict(pre[si].state_dict()); FE.fit(mf,xN,yN,EFT); ft_models.append(mf)
        # per-patient RMSE
        pids_=list(patd); rmse_sc=[]; rmse_ft=[]
        for p in pids_:
            Xp,Yp=patd[p]
            ps=preds_ensemble(sc_models,Xp); pf=preds_ensemble(ft_models,Xp)
            rmse_sc.append(np.sqrt(np.mean((ps[:,5]-Yp[:,5])**2))); rmse_ft.append(np.sqrt(np.mean((pf[:,5]-Yp[:,5])**2)))
        rmse_sc=np.array(rmse_sc); rmse_ft=np.array(rmse_ft); diff=rmse_sc-rmse_ft
        # bootstrap over patients
        rng=np.random.RandomState(0); n=len(pids_); bs_sc=[]; bs_ft=[]; bs_d=[]
        for _ in range(B):
            ii=rng.randint(0,n,n); bs_sc.append(rmse_sc[ii].mean()); bs_ft.append(rmse_ft[ii].mean()); bs_d.append(diff[ii].mean())
        def pci(a): a=np.array(a); return float(a.mean()),float(np.percentile(a,2.5)),float(np.percentile(a,97.5))
        sm=pci(bs_sc); fm=pci(bs_ft); dm=pci(bs_d)
        print(f"\n===== {c} | {n} test patients | per-patient bootstrap(B={B}) =====",flush=True)
        print(f"  scratch  RMSE {sm[0]:.2f} [{sm[1]:.2f},{sm[2]:.2f}]",flush=True)
        print(f"  finetune RMSE {fm[0]:.2f} [{fm[1]:.2f},{fm[2]:.2f}]",flush=True)
        print(f"  diff(sc-ft)   {dm[0]:.2f} [{dm[1]:.2f},{dm[2]:.2f}]  {'** 稳健(CI>0)' if dm[1]>0 else 'ns'}  | 患者中 {int((diff>0).sum())}/{n} finetune更好",flush=True)
        out[c]={"n_patients":n,"scratch":list(sm),"finetune":list(fm),"diff":list(dm),"favor_ft":int((diff>0).sum())}
    json.dump(out,open(os.path.join(HERE,"bootstrap_results.json"),"w"),indent=2,default=list)
    print("\nSaved bootstrap_results.json",flush=True)
if __name__=="__main__": main()
