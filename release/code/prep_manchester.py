"""prep_manchester.py — Manchester CGM 预处理: mmol/L->mg/dL, 重采样到规则5min网格, 切(12->6)窗+tod
输出 manchester_windows.npz (X,Y,TOD, PID) 与 Ohio/sim 同格式(mg/dL)。作第二外验队列。"""
import numpy as np, pandas as pd, glob, os
HERE=os.path.dirname(os.path.abspath(__file__)); H,F=12,6; MM2MG=18.0182; MAXGAP=3  # 允许桶内插值的最大连续空桶
def load(f):
    d=pd.read_csv(f); d['t']=pd.to_datetime(d['bg_ts'],format="%d/%m/%Y %H:%M",errors='coerce')
    d['v']=pd.to_numeric(d['value'],errors='coerce')*MM2MG
    d=d.dropna(subset=['t','v']).sort_values('t')
    d=d[(d['v']>=20)&(d['v']<=500)]
    # 5-min grid bins (floor), mean per bin
    d['bin']=d['t'].dt.floor('5min')
    g=d.groupby('bin')['v'].mean()
    # reindex to full 5-min range, mark gaps
    idx=pd.date_range(g.index.min(),g.index.max(),freq='5min')
    s=g.reindex(idx)
    # interpolate short gaps (<=MAXGAP consecutive NaN), keep long gaps NaN
    s_i=s.interpolate(limit=MAXGAP, limit_area='inside')
    return s_i
def windows(s):
    v=s.values; tt=s.index; X,Y,T=[],[],[]
    miss=np.isnan(v); run=[]
    for k in range(len(v)):
        if miss[k]:
            if len(run)>=H+F:
                for j in range(H,len(run)-F):
                    seg=[r[0] for r in run]; X.append(seg[j-H:j]); Y.append(seg[j:j+F])
                    tod=(run[j-1][1].hour*60+run[j-1][1].minute)/1440.0; T.append(tod)
            run=[]
        else: run.append((v[k],tt[k]))
    if len(run)>=H+F:
        for j in range(H,len(run)-F):
            seg=[r[0] for r in run]; X.append(seg[j-H:j]); Y.append(seg[j:j+F])
            T.append((run[j-1][1].hour*60+run[j-1][1].minute)/1440.0)
    return X,Y,T
if __name__=="__main__":
    fs=sorted(glob.glob(os.path.join(HERE,"manchester_raw","**","UoMGlucose*.csv"),recursive=True))
    X,Y,T,PID=[],[],[],[]
    for f in fs:
        pid=os.path.basename(f).replace("UoMGlucose","").replace(".csv","")
        s=load(f); x,y,t=windows(s); X+=x; Y+=y; T+=t; PID+=[pid]*len(x)
        print(f"  {pid}: {len(x)} windows")
    X=np.array(X,np.float32); Y=np.array(Y,np.float32); T=np.array(T,np.float32); PID=np.array(PID)
    np.savez(os.path.join(HERE,"manchester_windows.npz"),X=X,Y=Y,TOD=T,PID=PID)
    print(f"\nsaved manchester_windows.npz X{X.shape} | CGM {X.min():.0f}-{X.max():.0f} mean {X.mean():.0f} | {len(set(PID))} participants")
    print(f"hypo(y30<70) {(Y[:,5]<70).sum()} hyper(y30>180) {(Y[:,5]>180).sum()}")
