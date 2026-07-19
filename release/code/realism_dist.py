"""realism_dist.py — ③分布增强版: v2原始仿真 vs v3分布增强仿真 的预训迁移对比
成 IF: v3(分布贴近真实)预训的 zeroshot/低N finetune RMSE < v2(控制太好)。"""
import numpy as np, torch, torch.nn as nn, os, json, time, warnings
warnings.filterwarnings("ignore")
import s2r_final_eval as FE
HERE=os.path.dirname(os.path.abspath(__file__)); SMOKE=os.environ.get("SMOKE","0")=="1"
def main():
    D=FE.load_all()
    v2=np.load(os.path.join(HERE,"sim_windows_v2.npz")); v3=np.load(os.path.join(HERE,"sim_windows_v3.npz"))
    SIMS={"v2-raw(mean130)":(v2["X"],v2["Y"]),"v3-broadened(mean~154)":(v3["X"],v3["Y"])}
    SEEDS=[0,1] if SMOKE else [0,1,2,3,4]; Ns=[100,300,1000]
    EPRE=2 if SMOKE else 8; EFT=6 if SMOKE else 20
    cohorts={"Ohio":("ohio_tr","ohio_te"),"Manchester":("man_tr","man_te")}
    for nm,(Xx,Yy) in SIMS.items():
        a=Xx.reshape(-1); print(f"{nm}: {len(Xx)} win, mean {a.mean():.0f} TAR {np.mean(a>180)*100:.0f}% TBR {np.mean(a<70)*100:.0f}%",flush=True)
    acc={s:{c:{"zeroshot":[],**{f"ft{n}":[] for n in Ns}} for c in cohorts} for s in SIMS}
    for seed in SEEDS:
        for sname,(Xs,Ys) in SIMS.items():
            torch.manual_seed(seed); np.random.seed(seed); t0=time.time()
            pre=FE.Former(); FE.fit(pre,Xs,Ys,EPRE); psd={k:v.clone() for k,v in pre.state_dict().items()}
            for c in cohorts:
                Xtr,Ytr=D[cohorts[c][0]]; Xte,Yte=D[cohorts[c][1]]
                acc[sname][c]["zeroshot"].append(FE.rr(pre,Xte,Yte)[0])
                for N in Ns:
                    idx=np.random.RandomState(seed*100+N).choice(len(Xtr),min(N,len(Xtr)),replace=False)
                    mf=FE.Former(); mf.load_state_dict(psd); FE.fit(mf,Xtr[idx],Ytr[idx],EFT)
                    acc[sname][c][f"ft{N}"].append(FE.rr(mf,Xte,Yte)[0])
            print(f"  seed{seed} {sname} [{time.time()-t0:.0f}s]",flush=True)
    out={}
    for c in cohorts:
        print(f"\n===== {c} | 30min RMSE mean±95%CI (K={len(SEEDS)}) =====",flush=True)
        print(f"{'setting':10}{'v2-raw':>15}{'v3-broadened':>16}",flush=True); out[c]={}
        for key in ["zeroshot"]+[f"ft{n}" for n in Ns]:
            m2,c2=FE.ci(acc["v2-raw(mean130)"][c][key]); m3,c3=FE.ci(acc["v3-broadened(mean~154)"][c][key])
            print(f"{key:10}{m2:>8.2f}±{c2:<5.2f}{m3:>8.2f}±{c3:<5.2f} {'<-v3更好' if m3<m2 else ''}",flush=True)
            out[c][key]={"v2":[m2,c2],"v3":[m3,c3],
                         "per_seed_v2":acc["v2-raw(mean130)"][c][key],
                         "per_seed_v3":acc["v3-broadened(mean~154)"][c][key]}
    json.dump(out,open(os.path.join(HERE,"realism_dist_results.json"),"w"),indent=2,default=list)
    print("\nSaved realism_dist_results.json",flush=True)
if __name__=="__main__": main()
