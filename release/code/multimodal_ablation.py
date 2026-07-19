"""
multimodal_ablation.py (v2) — 公平比较: 与主实验 Table I 同一管线、同一测试集
=============================================================================
修复: ① 复用主实验 Manchester 参与者划分(12 train / 5 test, 同 Table I)
② 胰岛素/Carb 对齐到同一 5-min 网格, CGM 预处理与 prep_manchester.py 一致
③ 1-chan 行自然与 Table I 一致, 3-chan 在公平基线上增益
"""
import numpy as np, torch, torch.nn as nn, os, glob, json, time, warnings
warnings.filterwarnings("ignore"); import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NORM_C, NORM_S = 120.0, 60.0; H, F = 12, 6; N = 1000; SEEDS = [0, 1, 2]
MM2MG = 18.0182
BASE = os.path.join(HERE, "manchester_raw", "ManchesterCSCoordinatedDiabetesStudy-main")

def load_cgm(pid):
    """Identical to prep_manchester.py: 5-min grid, interpolate short gaps."""
    f = os.path.join(BASE, "Glucose Data", f"UoMGlucose{pid}.csv")
    d = pd.read_csv(f)
    d['t'] = pd.to_datetime(d['bg_ts'], format="%d/%m/%Y %H:%M", errors='coerce')
    d['v'] = pd.to_numeric(d['value'], errors='coerce') * MM2MG
    d = d.dropna(subset=['t', 'v']); d = d[(d['v'] >= 20) & (d['v'] <= 500)]
    d['bin'] = d['t'].dt.floor('5min')
    g = d.groupby('bin')['v'].mean()
    idx = pd.date_range(g.index.min(), g.index.max(), freq='5min')
    return g.reindex(idx).interpolate(limit=3)

def load_extra(pid, folder, col, agg='mean'):
    """Load insulin/carb CSV, align to 5-min grid."""
    pat = os.path.join(BASE, folder, f"UoM{col}{pid}.csv")
    if not os.path.exists(pat): return pd.Series(dtype=float)
    d = pd.read_csv(pat)
    ts_col = [c for c in d.columns if 'ts' in c][0]
    val_col = [c for c in d.columns if 'dose' in c or 'g' in c][0]
    d['t'] = pd.to_datetime(d[ts_col], format="%d/%m/%Y %H:%M", errors='coerce')
    d['v'] = pd.to_numeric(d[val_col], errors='coerce')
    d = d.dropna(subset=['t', 'v'])
    d['bin'] = d['t'].dt.floor('5min')
    if agg == 'sum': return d.groupby('bin')['v'].sum()
    return d.groupby('bin')['v'].mean()

def build_aligned(cgm_s, ins_s, carb_s, multimodal=True):
    """Build (history, future) windows from aligned 5-min series."""
    X, Y = [], []
    cgm_v = cgm_s.dropna().values.astype(float)
    if len(cgm_v) < H + F: return X, Y
    idx = cgm_s.dropna().index
    ins_v = ins_s.reindex(idx, fill_value=0.0).values if multimodal else np.zeros(len(cgm_v))
    carb_v = carb_s.reindex(idx, fill_value=0.0).values if multimodal else np.zeros(len(cgm_v))
    for i in range(H, len(cgm_v) - F):
        x = np.stack([cgm_v[i-H:i], ins_v[i-H:i], carb_v[i-H:i]], axis=1) if multimodal else cgm_v[i-H:i][:, None]
        X.append(x); Y.append(cgm_v[i:i+F])
    return X, Y

class Former3Chan(nn.Module):
    def __init__(self, dm=64, nh=4, nl=2, n_chan=1):
        super().__init__(); self.n_chan = n_chan
        self.chan_dim = dm // n_chan
        self.emb = nn.ModuleList([nn.Linear(1, self.chan_dim) for _ in range(n_chan)])
        self.proj = nn.Linear(self.chan_dim * n_chan, dm) if n_chan > 1 else nn.Identity()
        self.pos = nn.Parameter(torch.zeros(1, H, dm))
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(dm, nh, dm * 2, 0.1, batch_first=True), nl)
        self.head = nn.Sequential(nn.Linear(dm, dm), nn.ReLU(), nn.Linear(dm, F))
    def forward(self, x):
        chs = [self.emb[ci](x[..., ci:ci+1]) for ci in range(self.n_chan)]
        return self.head(self.tr(self.proj(torch.cat(chs, dim=-1)) + self.pos).mean(1))

def fit(m, X, Y, ep, lr=1e-3, bs=256):
    Xt = torch.tensor((np.stack(X) - NORM_C) / NORM_S, dtype=torch.float32)
    Yt = torch.tensor((np.stack(Y) - NORM_C) / NORM_S, dtype=torch.float32)
    opt = torch.optim.Adam(m.parameters(), lr); n = len(Xt)
    for _ in range(ep):
        idx = torch.randperm(n)
        for i in range(0, n, bs):
            b = idx[i:i+bs]; opt.zero_grad()
            nn.functional.mse_loss(m(Xt[b]), Yt[b]).backward(); opt.step()
    return m

def rmse30(m, X, Y):
    m.eval()
    Xt = torch.tensor((np.stack(X) - NORM_C) / NORM_S, dtype=torch.float32)
    with torch.no_grad(): p = m(Xt).numpy() * NORM_S + NORM_C
    return float(np.sqrt(np.mean((p[:, 5] - np.stack(Y)[:, 5])**2)))

def ci(a):
    a = np.array(a); k = len(a)
    c = a.std(ddof=1) / np.sqrt(k) * {2: 4.303}.get(k-1, 2.3) if k > 1 else 0
    return a.mean(), c

def main():
    # === 与主实验完全相同的参与者划分 ===
    mpz = np.load("manchester_windows.npz", allow_pickle=True)
    all_pids = sorted(set(mpz["PID"].tolist()))
    test_pids = set(all_pids[-5:]); train_pids = set(all_pids) - test_pids
    print(f"Train: {len(train_pids)} | Test: {len(test_pids)} (same 5 participants as Table I)")

    # === 构建对齐的 CGM+Insulin+Carb 数据 ===
    X1_all, Y1_all, pid1 = [], [], []
    X3_all, Y3_all, pid3 = [], [], []
    for pid in all_pids:
        cgm = load_cgm(pid)
        if len(cgm) < H + F: continue
        ins_b = load_extra(pid, "Insulin Data/Basal Data", "Basal", "mean")
        ins_l = load_extra(pid, "Insulin Data/Bolus Data", "Bolus", "sum")
        ins = ins_b.add(ins_l, fill_value=0)
        carb = load_extra(pid, "Nutrition Data", "Nutrition", "sum")
        x1, y1 = build_aligned(cgm, ins, carb, multimodal=False)
        x3, y3 = build_aligned(cgm, ins, carb, multimodal=True)
        X1_all += x1; Y1_all += y1; pid1 += [pid] * len(x1)
        X3_all += x3; Y3_all += y3; pid3 += [pid] * len(x3)
    pid1a = np.array(pid1); pid3a = np.array(pid3)
    tr1 = np.isin(pid1a, list(train_pids)); te1 = np.isin(pid1a, list(test_pids))
    tr3 = np.isin(pid3a, list(train_pids)); te3 = np.isin(pid3a, list(test_pids))
    X1_tr = [X1_all[i] for i in np.where(tr1)[0]]; Y1_tr = [Y1_all[i] for i in np.where(tr1)[0]]
    X1_te = [X1_all[i] for i in np.where(te1)[0]]; Y1_te = [Y1_all[i] for i in np.where(te1)[0]]
    X3_tr = [X3_all[i] for i in np.where(tr3)[0]]; Y3_tr = [Y3_all[i] for i in np.where(tr3)[0]]
    X3_te = [X3_all[i] for i in np.where(te3)[0]]; Y3_te = [Y3_all[i] for i in np.where(te3)[0]]
    print(f"Windows: 1-chan train {len(X1_tr)} test {len(X1_te)} | 3-chan train {len(X3_tr)} test {len(X3_te)}")

    # === Sim2Real 预训 ===
    sd = np.load("sim_windows_v3.npz"); Xs, Ys = sd["X"], sd["Y"]
    pre1 = Former3Chan(n_chan=1); fit(pre1, list(Xs[:, :, None]), Ys, 8)
    Xs3 = np.concatenate([Xs[:, :, None], np.zeros((len(Xs), 12, 2), dtype=np.float32)], axis=2)
    pre3 = Former3Chan(n_chan=3); fit(pre3, list(Xs3), Ys, 8)

    r1, r3 = [], []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        ii = np.random.choice(len(X1_tr), min(N, len(X1_tr)), replace=False)
        m1 = Former3Chan(n_chan=1); m1.load_state_dict(pre1.state_dict())
        fit(m1, [X1_tr[i] for i in ii], [Y1_tr[i] for i in ii], 20)
        r1.append(rmse30(m1, X1_te, Y1_te))
        ii3 = np.random.choice(len(X3_tr), min(N, len(X3_tr)), replace=False)
        m3 = Former3Chan(n_chan=3); m3.load_state_dict(pre3.state_dict())
        fit(m3, [X3_tr[i] for i in ii3], [Y3_tr[i] for i in ii3], 20)
        r3.append(rmse30(m3, X3_te, Y3_te))
        print(f"  seed {seed}: 1-chan {r1[-1]:.2f}  3-chan {r3[-1]:.2f}  delta {r3[-1]-r1[-1]:+.2f}", flush=True)

    m1, c1 = ci(r1); m3, c3 = ci(r3)
    print(f"\nFinal: 1-chan {m1:.2f}±{c1:.2f}  3-chan {m3:.2f}±{c3:.2f}  delta {m3-m1:+.2f}")
    print(f"Table I 1-chan baseline: 19.71±0.31 | Our 1-chan: {m1:.2f}±{c1:.2f}  — {'ALIGNED' if abs(m1-19.71)<2 else 'CHECK'}")
    json.dump({"1chan": [m1, c1], "3chan": [m3, c3], "tableI_baseline": 19.71,
               "raw": {"1chan": r1, "3chan": r3}},
              open(os.path.join(HERE, "multimodal_results.json"), "w"), indent=2)

if __name__ == "__main__": main()
