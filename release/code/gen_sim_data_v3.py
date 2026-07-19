"""gen_sim_data_v3.py — 分布增强: 域随机化控制质量, 让仿真分布靠近真实T1D
每个患者-日随机一个(basal倍率,bolus比例)控制画像: 从良控到欠治疗(高血糖)。
目标分布: mean~150, TAR~25%, TBR~3% (贴近 Ohio/Manchester)。5min+tod。"""
import numpy as np, warnings, os, time
warnings.filterwarnings("ignore")
from simglucose.simulation.env import T1DSimEnv as _Env
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.actuator.pump import InsulinPump
from simglucose.simulation.scenario_gen import RandomScenario
from simglucose.controller.base import Action
from datetime import datetime
import pkg_resources, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__))
vp=pd.read_csv(pkg_resources.resource_filename("simglucose","params/vpatient_params.csv"))
q=pd.read_csv(pkg_resources.resource_filename("simglucose","params/quest.csv"))
P={r["Name"]:r for _,r in vp.iterrows()}; CR=dict(zip(q["Name"],q["CR"])); CF=dict(zip(q["Name"],q["CF"]))
def b0(pt): return P[pt]["u2ss"]*P[pt]["BW"]/6000.0
PATIENTS=[f"{t}#{i:03d}" for t in ["adolescent","adult","child"] for i in range(1,11)]
H,F=12,6; DAYS=int(os.environ.get("DAYS","5")); STEPD=288

def run_day(pt,seed):
    b=b0(pt); cr=CR[pt]; cf=CF[pt]; rng=np.random.RandomState(seed)
    # 域随机化控制画像: 欠治疗为主(u_basal<=1.1, u_bolus<1) -> 更多高血糖, 少低血糖
    u_basal=rng.uniform(0.7,1.4); u_bolus=rng.uniform(0.6,1.1)
    scen=RandomScenario(start_time=datetime(2018,1,1,rng.randint(0,24),0,0), seed=rng.randint(0,2**31))
    pat=T1DPatient(P[pt],random_init_bg=False,seed=rng.randint(0,2**31))
    sen=CGMSensor.withName("GuardianRT",seed=rng.randint(0,2**31)); pump=InsulinPump.withName("Insulet")
    env=_Env(pat,sen,pump,scen); env.reset()
    st=env.sample_time; cg=[]; tod=[]; prev_meal=0.0
    o,r,d,info=env.step(Action(basal=b*u_basal,bolus=0.0)); g=float(o.CGM)
    for k in range(STEPD):
        cg.append(g); tod.append((env.time.hour*60+env.time.minute)/1440.0)
        bol=0.0
        if prev_meal>0: bol=u_bolus*max(0.0,(prev_meal*st)/cr+(1.0 if g>150 else 0.0)*(g-140)/cf)/st
        basal=b*u_basal*rng.uniform(0.85,1.15)   # 日内小抖动
        o,r,d,info=env.step(Action(basal=basal,bolus=bol)); g=float(o.CGM); prev_meal=float(info["meal"])
        if d: break
    return np.array(cg), np.array(tod)
def windows(cg,tod):
    X,Y,T=[],[],[]
    for i in range(H,len(cg)-F): X.append(cg[i-H:i]); Y.append(cg[i:i+F]); T.append(tod[i-1])
    return X,Y,T
if __name__=="__main__":
    t0=time.time(); X,Y,T=[],[],[]
    for pi,pt in enumerate(PATIENTS):
        for day in range(DAYS):
            cg,tod=run_day(pt,7000*pi+day); x,y,tt=windows(cg,tod); X+=x;Y+=y;T+=tt
        if (pi+1)%10==0: print(f"  {pi+1}/30 windows {len(X)} [{time.time()-t0:.0f}s]",flush=True)
    X=np.array(X,np.float32);Y=np.array(Y,np.float32);T=np.array(T,np.float32)
    a=X.reshape(-1)
    print(f"v3 dist: mean {a.mean():.0f} TIR {np.mean((a>=70)&(a<=180))*100:.0f}% TAR {np.mean(a>180)*100:.0f}% TBR {np.mean(a<70)*100:.0f}%",flush=True)
    np.savez(os.path.join(HERE,"sim_windows_v3.npz"),X=X,Y=Y,TOD=T)
    print(f"saved sim_windows_v3.npz X{X.shape} [{time.time()-t0:.0f}s]",flush=True)
