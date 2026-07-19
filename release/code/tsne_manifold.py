"""
tsne_manifold.py — t-SNE 可视化: 噪声注入 vs 分布增强的流形解释
=================================================================
四组对比: Real(Ohio) / v2-raw-sim / v3-broadened-sim / noise-injected-sim
t-SNE降到2D, 展示: v3更贴近Real流形, noise-injected原地抖动(不挪动分布中心)
论证: 预训练本质学的是"流形"而非"噪声纹理" — 分布增强有效, 噪声注入无效的深层原因。
"""
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt, json, os, warnings
from sklearn.manifold import TSNE
warnings.filterwarnings("ignore")
import s2r_final_eval as FE

HERE = os.path.dirname(os.path.abspath(__file__))
N_SAMPLE = 800

# Load data
ohio_tr, _ = FE.ohio_wins(sorted(__import__('glob').glob(os.path.join(HERE, "ohio_raw", "**", "*-ws-training_processed.csv"), recursive=True))[:6])
sd2 = np.load("sim_windows_v2.npz"); sd3 = np.load("sim_windows_v3.npz")

# Sample
rng = np.random.RandomState(0)
real = ohio_tr[rng.choice(len(ohio_tr), N_SAMPLE, replace=False)]
v2 = sd2["X"][rng.choice(len(sd2["X"]), N_SAMPLE, replace=False)]
v3 = sd3["X"][rng.choice(len(sd3["X"]), N_SAMPLE, replace=False)]
# Noise-injected: add realistic CGM noise to v2 (std~2.0, AR(1))
ac = 0.3  # lag-1 autocorrelation
noise = np.zeros_like(v2)
e = rng.randn(len(v2), 12)
noise[:, 0] = e[:, 0]
for t in range(1, 12):
    noise[:, t] = ac * noise[:, t-1] + e[:, t]
noise = noise / noise.std(axis=1, keepdims=True) * 2.0
v2n = v2 + noise

# t-SNE
X = np.concatenate([real, v2, v3, v2n], axis=0)
labels = np.array(["Real (Ohio)"]*N_SAMPLE + ["v2-raw sim"]*N_SAMPLE + ["v3-broadened sim"]*N_SAMPLE + ["noise-injected sim"]*N_SAMPLE)
print(f"Running t-SNE on {len(X)} windows...", flush=True)
X_2d = TSNE(n_components=2, perplexity=30, random_state=0, max_iter=1000).fit_transform(X)

# Plot
mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42})
colors = {"Real (Ohio)": "#0072B2", "v2-raw sim": "#D55E00", "v3-broadened sim": "#009E73", "noise-injected sim": "#999999"}
markers = {"Real (Ohio)": "o", "v2-raw sim": "s", "v3-broadened sim": "D", "noise-injected sim": "x"}
alphas = {"Real (Ohio)": 0.5, "v2-raw sim": 0.4, "v3-broadened sim": 0.6, "noise-injected sim": 0.3}
zs = {"Real (Ohio)": 2, "v2-raw sim": 1, "v3-broadened sim": 3, "noise-injected sim": 0}

fig, ax = plt.subplots(figsize=(7.16, 4.5), constrained_layout=True)

for lbl in ["noise-injected sim", "v2-raw sim", "v3-broadened sim", "Real (Ohio)"]:
    mask = labels == lbl
    ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=colors[lbl], marker=markers[lbl],
               alpha=alphas[lbl], s=12, zorder=zs[lbl], label=lbl, edgecolors="white", linewidth=0.2)

ax.set_xlabel("t-SNE Dimension 1"); ax.set_ylabel("t-SNE Dimension 2")
ax.set_title("Manifold Perspective: Why Noise Injection Fails and Distribution Broadening Works",
             fontweight="bold", fontsize=9)
ax.legend(loc="upper right", fontsize=7, framealpha=0.85, markerscale=1.5)
ax.grid(True, alpha=0.2, lw=0.3)

# Annotation boxes
ax.annotate("v3-broadened shifts\ntoward Real manifold", xy=(0.6, 0.75), xycoords="axes fraction",
            fontsize=7, ha="center", color=colors["v3-broadened sim"],
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#009E73", alpha=0.8, lw=0.5))
ax.annotate("Noise injection = local jitter\n(same center as v2-raw)",
            xy=(0.25, 0.25), xycoords="axes fraction", fontsize=7, ha="center", color=colors["noise-injected sim"],
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999999", alpha=0.8, lw=0.5))

OUT = os.path.join(HERE, "figures")
for ext in ["pdf", "png"]:
    fig.savefig(os.path.join(OUT, f"fig_tsne_manifold.{ext}"), dpi=300)
print(f"Saved fig_tsne_manifold.pdf/png")
