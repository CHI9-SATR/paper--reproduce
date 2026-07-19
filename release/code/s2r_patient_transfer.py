"""
s2r_patient_transfer.py — Patient-to-patient transfer baseline
Compares: scratch vs patient-transfer vs Sim2Real at N=100,1000
Ohio→Manchester and Manchester→Ohio, K=5 seeds
"""
import numpy as np, torch, torch.nn as nn, os, glob, json, time, warnings
warnings.filterwarnings("ignore"); import pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); SMOKE=os.environ.get("SMOKE","0")=="1"
H,F=12,6; C,S=120.0,60.0
def nz(x): return (x-C)/S
def dz(x): return x*S+C

# ---------- data (same as s2r_final_eval) ----------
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

def fit(m,X,Y,ep,lr=1e-3,bs=256):
    Xt=torch.tensor(nz(X));Yt=torch.tensor(nz(Y));opt=torch.optim.Adam(m.parameters(),lr);n=len(X)
    for _ in range(ep):
        idx=torch.randperm(n)
        for i in range(0,n,bs):
            b=idx[i:i+bs];opt.zero_grad();nn.functional.mse_loss(m(Xt[b]),Yt[b]).backward();opt.step()
    return m

def rr(m,X,Y):
    m.eval()
    with torch.no_grad(): p=dz(m(torch.tensor(nz(X))).numpy())
    return float(np.sqrt(np.mean((p[:,5]-Y[:,5])**2)))

TC={4:2.776,9:2.262}
def ci(a):
    a=np.array(a); mu=a.mean(); k=len(a); c=TC.get(k-1,2.3)*a.std(ddof=1)/np.sqrt(k) if k>1 else 0
    return mu,c

def main():
    D=load_all()
    Xs,Ys=D["sim"]
    SEEDS=[0,1] if SMOKE else [0,1,2,3,4]
    Ns=[100,1000] if SMOKE else [100,1000]
    EPRE=2 if SMOKE else 8; EFT=6 if SMOKE else 20; ESC=6 if SMOKE else 20

    # Transfer pairs: (source_cohort_train, target_cohort_train, target_cohort_test)
    transfers = {
        "O→M": ("ohio_tr","man_tr","man_te"),
        "M→O": ("man_tr","ohio_tr","ohio_te"),
    }

    # ----- Sim2Real (from existing final_eval_results.json) -----
    with open(os.path.join(HERE,"final_eval_results.json")) as f:
        sim_data = json.load(f)

    # ----- Patient transfer -----
    acc = {t:{"scratch":{n:[] for n in Ns},
              "patient_tr":{n:[] for n in Ns},
              "sim2real":{n:[] for n in Ns}} for t in transfers}

    for si,seed in enumerate(SEEDS):
        torch.manual_seed(seed); np.random.seed(seed); t0=time.time()

        # Sim pretraining (shared)
        pre_sim=Former(); fit(pre_sim,Xs,Ys,EPRE); sim_sd={k:v.clone() for k,v in pre_sim.state_dict().items()}

        # Patient pretraining: Ohio on all its training data, Manchester on all its training data
        # Ohio pretrained model
        pre_oh=Former(); fit(pre_oh,D["ohio_tr"][0],D["ohio_tr"][1],EPRE); oh_sd={k:v.clone() for k,v in pre_oh.state_dict().items()}
        # Manchester pretrained model
        pre_man=Former(); fit(pre_man,D["man_tr"][0],D["man_tr"][1],EPRE); man_sd={k:v.clone() for k,v in pre_man.state_dict().items()}

        for tname, (src_tr, tgt_tr, tgt_te) in transfers.items():
            Xtr,Ytr = D[tgt_tr]; Xte,Yte = D[tgt_te]
            # Choose the right pretrained weights
            pt_sd = oh_sd if tname=="O→M" else man_sd

            for N in Ns:
                idx=np.random.RandomState(seed*100+N).choice(len(Xtr),min(N,len(Xtr)),replace=False)
                xN,yN=Xtr[idx],Ytr[idx]

                # Scratch
                ms=Former(); fit(ms,xN,yN,ESC)
                acc[tname]["scratch"][N].append(rr(ms,Xte,Yte))

                # Patient transfer: pretrain on source cohort, finetune on target
                mp=Former(); mp.load_state_dict(pt_sd); fit(mp,xN,yN,EFT)
                acc[tname]["patient_tr"][N].append(rr(mp,Xte,Yte))

                # Sim2Real: pretrain on simulator, finetune on target
                mf=Former(); mf.load_state_dict(sim_sd); fit(mf,xN,yN,EFT)
                acc[tname]["sim2real"][N].append(rr(mf,Xte,Yte))

        print(f"  seed {seed} done [{time.time()-t0:.0f}s]",flush=True)

    # ----- Report -----
    out = {}
    print(f"\n===== Patient-to-Patient Transfer Baseline (K={len(SEEDS)}) =====",flush=True)
    for tname in transfers:
        print(f"\n--- {tname} ---")
        print(f"{'N':>6} {'scratch':>14} {'patient_tr':>14} {'sim2real':>14} {'pt_gain%':>8} {'s2r_gain%':>8}",flush=True)
        rows={}
        for N in Ns:
            sm,sc=ci(acc[tname]["scratch"][N])
            pm,pc=ci(acc[tname]["patient_tr"][N])
            fm,fc=ci(acc[tname]["sim2real"][N])
            pg=(sm-pm)/sm*100; sg=(sm-fm)/sm*100
            print(f"{N:>6} {sm:>7.2f}±{sc:<5.2f} {pm:>7.2f}±{pc:<5.2f} {fm:>7.2f}±{fc:<5.2f} {pg:>7.1f}% {sg:>7.1f}%",flush=True)
            rows[N]={"scratch":[sm,sc],"patient_tr":[pm,pc],"sim2real":[fm,fc],
                     "patient_tr_gain":pg,"sim2real_gain":sg,
                     "_raw_scratch":acc[tname]["scratch"][N],
                     "_raw_patient_tr":acc[tname]["patient_tr"][N],
                     "_raw_sim2real":acc[tname]["sim2real"][N]}
        out[tname]=rows

    json.dump(out,open(os.path.join(HERE,"patient_transfer_results.json"),"w"),indent=2,default=list)
    print("\nSaved patient_transfer_results.json",flush=True)

    # ---- Also include sim2real from main results for the transfer directions ----
    print("\n===== Comparison: Sim2Real (main) vs Patient Transfer =====")
    for cohort_name, tname in [("Ohio","M→O"),("Manchester","O→M")]:
        main = sim_data[cohort_name]["data_eff"]
        pt_rows = out[tname]
        print(f"\n{cohort_name} (target):")
        print(f"{'N':>6} {'scratch':>14} {'patient_tr':>14} {'sim2real':>14} {'pt_gain':>8} {'s2r_gain':>8}",flush=True)
        for N_str in ["100","1000"]:
            if N_str not in pt_rows: continue
            sm,sc=main[N_str]["scratch"]
            pm,pc=pt_rows[N_str]["patient_tr"]
            fm,fc=pt_rows[N_str]["sim2real"]
            pg=(sm-pm)/sm*100; sg=(sm-fm)/sm*100
            print(f"{N_str:>6} {sm:>7.2f}±{sc:<5.2f} {pm:>7.2f}±{pc:<5.2f} {fm:>7.2f}±{fc:<5.2f} {pg:>7.1f}% {sg:>7.1f}%",flush=True)

if __name__=="__main__": main()
