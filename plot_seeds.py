
import glob
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN columns after a run ends
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ---- fill these in --------------------------------------------------------------------
# figure name -> title, output file, and {line label: [run folders, one per seed]}
FIGURES = {
    "pivot_algos": dict(
        title="PPO vs Double DQN: pivot steering",
        out="seeds_pivot_ppo_vs_ddqn.png",
        groups={
            "PPO":  ["runs/pivot_seed0_PPO_h4_1", "runs/pivot_seed1_PPO_h4_1", "runs/pivot_seed2_PPO_h4_1"],
            "DDQN": ["runs/ddqn_pivot_seed0_h4_2", "runs/ddqn_pivot_seed1_h4_1", "runs/ddqn_pivot_seed2_h4_1"],
        }),
    "arc_algos": dict(
        title="PPO vs Double DQN: arc steering",
        out="seeds_arc_ppo_vs_ddqn.png",
        groups={
            "PPO":  ["runs/arc_seed0_PPO_h4_1", "runs/arc_seed1_PPO_h4_1", "runs/arc_seed2_h4_1"],
            "DDQN": ["runs/ddqn_arc_seed0_h4_1", "runs/ddqn_arc_seed1_h4_1", "runs/ddqn_arc_seed2_h4_1"],
        }),
    "pivot_ppo": dict(
        title="PPO changes: pivot steering",
        out="seeds_pivot_ppo_changes.png",
        groups={
            "PPO":                  ["runs/pivot_seed0_PPO_h4_1", "runs/pivot_seed1_PPO_h4_1", "runs/pivot_seed2_PPO_h4_1"],
            "PPO + BC":             ["runs/pivot_seed0_bc_h4_1", "runs/pivot_seed1_bc_h4_1", "runs/pivot_seed2_bc_h4_1"],
            "Harder early levels":  ["runs/pivot_seed0_PPO_h4_adjustedRewards_1", "runs/pivot_seed1_PPO_h4_adjustedRewards_1", "runs/pivot_seed2_PPO_h4_adjustedRewards_1"],
            "+ Faster rover":       ["runs/pivot_seed0_PPO_h4_adjustedRewardsSpeed_1", "runs/pivot_seed1_PPO_h4_adjustedRewardsSpeed_1", "runs/pivot_seed2_PPO_h4_adjustedRewardsSpeed_1"],
        }),
    "arc_ppo": dict(
        title="PPO changes: arc steering",
        out="seeds_arc_ppo_changes.png",
        groups={
            "PPO":                  ["runs/arc_seed0_PPO_h4_1", "runs/arc_seed1_PPO_h4_1", "runs/arc_seed2_h4_1"],
            "PPO + BC":             ["runs/arc_seed0_bc_h4_1", "runs/arc_seed1_bc_h4_1", "runs/arc_seed2_bc_h4_1"],
            "Harder levels + faster rover": ["runs/arc_seed0_PPO_h4_adjustedRewardsSpeed_1", "runs/arc_seed1_PPO_h4_adjustedRewardsSpeed_2", "runs/arc_seed2_PPO_h4_adjustedRewardsSpeed_1"],
            "+ Stop action":        ["runs/arc_seed0_PPO_h4_adjustedRewardsSpeed_stop_1", "runs/arc_seed1_PPO_h4_adjustedRewardsSpeed_stop_1", "runs/arc_seed2_PPO_h4_adjustedRewardsSpeed_stop_1"],
        }),
}
MAX_STEPS = 1_000_000      # cut every run off here
SMOOTH = 0.03              # smoothing window, as a fraction of MAX_STEPS
SHOW_BANDS = True          # False: mean lines only (cleanest)
SHOW_HIT_MOVING = False    # True: add a "hit moving object" panel
# ----------------------------------------------------------------------------------------

# one fixed color per method on every figure (high contrast; unknown labels get the spares)
COLORS = {"PPO": "#2F4A23", "DDQN": "#D9822B", "PPO + BC": "#9A9A9A",
          "Harder early levels": "#6A4C93", "Harder levels + faster rover": "#1F77B4",
          "+ Faster rover": "#1F77B4", "+ Stop action": "#B03A2E"}
SPARES = ["#6A4C93", "#1F77B4", "#B03A2E"]
GRID = np.linspace(0, MAX_STEPS, 400)


def load(folder, tag):
    files = glob.glob(f"{folder}/*tfevents*")
    assert files, f"no tfevents file in {folder}"
    ea = EventAccumulator(folder, size_guidance={"scalars": 0})
    ea.Reload()
    s = [x for x in ea.Scalars(tag) if x.step <= MAX_STEPS]
    return np.array([x.step for x in s], float), np.array([x.value for x in s], float)


def smooth(x, y):
    w = SMOOTH * MAX_STEPS
    c = np.concatenate([[0], np.cumsum(y)])
    lo = np.searchsorted(x, x - w / 2, "left")
    hi = np.searchsorted(x, x + w / 2, "right")
    return (c[hi] - c[lo]) / (hi - lo)


def on_grid(folder, tag, do_smooth):
    x, y = load(folder, tag)
    if do_smooth:
        y = smooth(x, y)
    # NaN past the end of a run that stopped early, so it doesn't drag the mean
    return np.where(GRID <= x[-1] + 0.01 * MAX_STEPS, np.interp(GRID, x, y), np.nan)


def make_figure(title, out, groups):
    panels = [("curriculum/success_rate", "Success rate\n(current level)", True)]
    if SHOW_HIT_MOVING:
        panels.append(("curriculum/hit_moving_rate", "Hit moving object", True))
    panels.append(("curriculum/level", "Curriculum level", False))
    ratios = [3] * (len(panels) - 1) + [1.2]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.4 * len(panels) + 0.2), sharex=True,
                             gridspec_kw=dict(height_ratios=ratios))
    spare = iter(SPARES)
    print(f"\n{title}")
    for label, folders in groups.items():
        color = COLORS.get(label) or next(spare)
        for ax, (tag, name, is_rate) in zip(axes, panels):
            runs = np.array([on_grid(f, tag, is_rate) for f in folders])
            mean = np.nanmean(runs, axis=0)
            ax.plot(GRID / 1e6, mean, color=color, lw=2.2,
                    label=f"{label} ({len(folders)} seed{'s' if len(folders) > 1 else ''})"
                    if tag == panels[0][0] else None)
            if SHOW_BANDS and is_rate and len(folders) > 1:
                ax.fill_between(GRID / 1e6, np.nanmin(runs, axis=0), np.nanmax(runs, axis=0),
                                color=color, alpha=0.15, lw=0)
        finals = [r[~np.isnan(r)][-1] for r in (on_grid(f, panels[0][0], True) for f in folders)]
        print(f"  {label}: final success per seed " + ", ".join(f"{v:.0%}" for v in finals)
              + f"  (mean {np.mean(finals):.0%})")

    for ax, (tag, name, is_rate) in zip(axes, panels):
        ax.set_ylabel(name)
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if is_rate:
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        else:
            ax.set_ylim(-0.2, 3.2); ax.set_yticks([0, 1, 2, 3])
    fig.legend(frameon=False, loc="upper left", ncol=2 if len(groups) > 2 else len(groups), bbox_to_anchor=(0.07, 0.945), fontsize=10)
    axes[-1].set_xlabel("Training steps (millions)")
    axes[-1].set_xlim(0, MAX_STEPS / 1e6)
    fig.suptitle(title, x=0.07, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.86 if len(groups) > 2 else 0.91))
    fig.savefig(out, dpi=200, transparent=True)
    plt.close(fig)
    print("  saved", out)


if __name__ == "__main__":
    for spec in FIGURES.values():
        make_figure(spec["title"], spec["out"], spec["groups"])