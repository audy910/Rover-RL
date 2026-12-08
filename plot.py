"""Plot training curves from a TensorBoard log folder.
usage: python plot_training.py <folder with tfevents file> <output.png> "<title>"
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as E
d, out, title = sys.argv[1], sys.argv[2], sys.argv[3]
e = E(d, size_guidance={"scalars": 0}); e.Reload()
def get(t):
    s = e.Scalars(t); return np.array([x.step for x in s]) / 1e6, np.array([x.value for x in s])
lx, lv = get("curriculum/level")
WINDOW = 0.02 * lx[-1]          # smooth over 2% of the run, measured in steps (PPO logs far less often than DQN)
def smooth(x, y):
    c = np.concatenate([[0], np.cumsum(y)])
    lo = np.searchsorted(x, x - WINDOW / 2, "left"); hi = np.searchsorted(x, x + WINDOW / 2, "right")
    return (c[hi] - c[lo]) / (hi - lo)
changes = [(lx[0], lv[0])] + [(lx[i], lv[i]) for i in range(1, len(lv)) if lv[i] != lv[i-1]]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
ends = [c[0] for c in changes[1:]] + [lx[-1]]
labels, group = [], []                 # neighboring levels too narrow to label share one label
def flush():
    if group:
        ids = [g[2] for g in group]
        name = f"Level {ids[0]}" if len(ids) == 1 else f"Levels {ids[0]}-{ids[-1]}"
        labels.append((max((group[0][0] + group[-1][1]) / 2, 0.03 * lx[-1]), name)); group.clear()
for (x0, lvl), x1 in zip(changes, ends):
    if x1 - x0 < 0.08 * lx[-1]:
        group.append((x0, x1, int(lvl)))
    else:
        flush(); group.append((x0, x1, int(lvl))); flush()
flush()
def levels(ax, label=False):
    for (x0, lvl), x1 in zip(changes, ends):
        if int(lvl) % 2: ax.axvspan(x0, x1, color="#f4f4f4", lw=0, zorder=0)
    if label:
        for xm, name in labels:
            ax.text(xm, 1.04, name, ha="center", va="bottom", color=TXT2, fontsize=9, transform=ax.get_xaxis_transform())
    for x0, _ in changes[1:]: ax.axvline(x0, color="#bbbbbb", lw=1, ls="--", zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax = axes[0]; levels(ax, True)
for tag, name, c in [("curriculum/success_rate", "Success", BLUE),
                     ("curriculum/hit_moving_rate", "Hit moving object", ORANGE),
                     ("curriculum/off_path_rate", "Off path", AQUA)]:
    x, y = get(tag); ys = smooth(x, y); ax.plot(x, ys, color=c, lw=2, label=name)
    ax.text(x[-1] + 0.02, ys[-1], f"{name} {ys[-1]:.0%}", color=TXT, va="center", fontsize=9)
ax.set_ylabel("Rate (last 200 episodes)"); ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
fig.legend(*ax.get_legend_handles_labels(), loc="upper left", frameon=False, ncol=3, bbox_to_anchor=(0.05, 0.965))
ax = axes[1]; levels(ax)
x, y = get("rollout/ep_rew_mean"); ys = smooth(x, y); ax.plot(x, ys, color=BLUE, lw=2)
ax.axhline(0, color="#999999", lw=1); ax.set_ylabel("Mean episode reward")
ax = axes[2]; levels(ax)
x, y = get("rollout/ep_len_mean"); ys = smooth(x, y); ax.plot(x, ys, color=BLUE, lw=2)
ax.set_ylabel("Mean episode length (steps)"); ax.set_xlabel("Training steps (millions)"); ax.set_ylim(bottom=0)
axes[0].set_xlim(0, lx[-1] * 1.13)
fig.suptitle(title, x=0.06, ha="left", color=TXT, fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out, dpi=160, facecolor="white")
print(f"saved {out}")
for x0, l in changes: print(f"level {int(l)} from {x0*1e3:.0f}k steps")
print(f"final (smoothed, at {lx[-1]*1e3:.0f}k steps):")
for tag in ["curriculum/success_rate", "curriculum/hit_moving_rate", "curriculum/off_path_rate"]:
    print(f"  {tag.split('/')[1]:<16} {smooth(*get(tag))[-1]:.0%}")