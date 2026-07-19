"""
s2r_multitask.py — ① 多任务: 回归(血糖) + 分类(未来低/高血糖事件), 共享编码器
==============================================================================
Sim2Real(v3预训 + Ohio N=1000微调), 两队列, 多种子±CI。
对比: 单任务(λ=0, 仅回归) vs 多任务(λ>0)。
指标: 回归30min RMSE(总体) + 分类AUC(低血糖事件/高血糖事件, 多任务新增的显式报警)。
标签: y_hypo=min(未来6)<70 ; y_hyper=max(未来6)>180。
用法: py -u s2r_multitask.py (SMOKE=1)
"""
import numpy as np, torch, torch.nn as nn, os, json, time, warnings
warnings.filterwarnings("ignore")
import s2r_final_eval as FE
HERE=os.path.dirname(os.path.abspath(__file__)); SMOKE=os.environ.get("SMOKE","0")=="1"
H,F=FE.H,FE.F
def labels(Y): return (Y.min(1)<70).astype(np.float32), (Y.max(1)>180).astype(np.float32)
def auc(score,lab):
    lab=np.asarray(lab);
    if lab.sum()<5 or (lab==0).sum()<5: return float('nan')
    order=np.argsort(score); ranks=np.empty(len(score)); ranks[order]=np.arange(1,len(score)+1)
    npos=lab.sum(); nneg=len(lab)-npos
    return float((ranks[lab==1].sum()-npos*(npos+1)/2)/(npos*nneg))

class MTFormer(nn.Module):
    def __init__(s,dm=64,nh=4,nl=2):
        super().__init__(); s.emb=nn.Linear(1,dm); s.pos=nn.Parameter(torch.zeros(1,H,dm))
        s.tr=nn.TransformerEncoder(nn.TransformerEncoderLayer(dm,nh,dm*2,0.1,batch_first=True),nl)
        s.reg=nn.Sequential(nn.Linear(dm,dm),nn.ReLU(),nn.Linear(dm,F))
        s.cls=nn.Sequential(nn.Linear(dm,dm),nn.ReLU(),nn.Linear(dm,2))
    def forward(s,x):
        h=s.tr(s.emb(x.unsqueeze(-1))+s.pos).mean(1); return s.reg(h), s.cls(h)

def fit(m,X,Y,ep,lam=0.0,lr=1e-3,bs=256):
    Xt=torch.tensor(FE.nz(X));Yt=torch.tensor(FE.nz(Y))
    yh,yr=labels(Y); L=torch.tensor(np.stack([yh,yr],1))
    opt=torch.optim.Adam(m.parameters(),lr);n=len(X)
    for _ in range(ep):
        idx=torch.randperm(n)
        for i in range(0,n,bs):
            b=idx[i:i+bs];opt.zero_grad();pr,pc=m(Xt[b])
            loss=nn.functional.mse_loss(pr,Yt[b])
            if lam>0: loss=loss+lam*nn.functional.binary_cross_entropy_with_logits(pc,L[b])
            loss.backward();opt.step()
    return m
def ev(m,X,Y):
    m.eval()
    with torch.no_grad(): pr,pc=m(torch.tensor(FE.nz(X))); pr=FE.dz(pr.numpy()); pc=torch.sigmoid(pc).numpy()
    rmse=float(np.sqrt(np.mean((pr[:,5]-Y[:,5])**2)))
    yh,yr=labels(Y)
    return rmse, auc(pc[:,0],yh), auc(pc[:,1],yr)

def main():
    D=FE.load_all()
    sim="sim_windows_v3.npz" if os.path.exists(os.path.join(HERE,"sim_windows_v3.npz")) else "sim_windows_v2.npz"
    sd=np.load(os.path.join(HERE,sim)); Xs,Ys=sd["X"],sd["Y"]
    SEEDS=[0,1] if SMOKE else [0,1,2,3,4]; EPRE=2 if SMOKE else 8; EFT=6 if SMOKE else 20; N=1000; LAM=0.5
    cohorts={"Ohio":("ohio_tr","ohio_te"),"Manchester":("man_tr","man_te")}
    print(f"pretrain={sim} seeds={SEEDS} N={N} lambda={LAM}",flush=True)
    acc={t:{c:{"rmse":[],"auc_hypo":[],"auc_hyper":[]} for c in cohorts} for t in ["single","multi"]}
    for seed in SEEDS:
        for tname,lam in [("single",0.0),("multi",LAM)]:
            torch.manual_seed(seed);np.random.seed(seed);t0=time.time()
            pre=MTFormer(); fit(pre,Xs,Ys,EPRE,lam=lam); psd={k:v.clone() for k,v in pre.state_dict().items()}
            for c in cohorts:
                Xtr,Ytr=D[cohorts[c][0]];Xte,Yte=D[cohorts[c][1]]
                idx=np.random.RandomState(seed*100+N).choice(len(Xtr),min(N,len(Xtr)),replace=False)
                mf=MTFormer(); mf.load_state_dict(psd); fit(mf,Xtr[idx],Ytr[idx],EFT,lam=lam)
                r,ah,ar=ev(mf,Xte,Yte)
                acc[tname][c]["rmse"].append(r); acc[tname][c]["auc_hypo"].append(ah); acc[tname][c]["auc_hyper"].append(ar)
            print(f"  seed{seed} {tname} [{time.time()-t0:.0f}s]",flush=True)
    out={}
    for c in cohorts:
        print(f"\n===== {c} (K={len(SEEDS)}) =====",flush=True); out[c]={}
        for t in ["single","multi"]:
            rm,rc=FE.ci(acc[t][c]["rmse"])
            ah=[x for x in acc[t][c]["auc_hypo"] if x==x]; ar=[x for x in acc[t][c]["auc_hyper"] if x==x]
            ahm=FE.ci(ah) if ah else (float('nan'),0); arm=FE.ci(ar) if ar else (float('nan'),0)
            print(f"  {t:7} RMSE={rm:.2f}±{rc:.2f}  AUC_hypo={ahm[0]:.3f}±{ahm[1]:.3f}  AUC_hyper={arm[0]:.3f}±{arm[1]:.3f}",flush=True)
            out[c][t]={"rmse":[rm,rc],"auc_hypo":list(ahm),"auc_hyper":list(arm),
                       "per_seed_rmse":acc[t][c]["rmse"]}
    json.dump(out,open(os.path.join(HERE,"multitask_results.json"),"w"),indent=2,default=list)
    print("\nSaved multitask_results.json",flush=True)
    print("成 IF: 多任务 RMSE 不劣于单任务, 且提供有效风险AUC(>0.8)。",flush=True)
if __name__=="__main__": main()
