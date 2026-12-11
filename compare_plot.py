"""Bar charts of success rate per steering type and level, with one dot per seed.

    python compare_plot.py

Uses the same model list, environment files and test maps as eval_all.py, and reads
its results from eval_results.csv, so the charts always match the report's numbers.
Anything missing from the CSV is evaluated here (in the right environment file) and
added to the CSV first.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eval_all import MODELS, ENV_MODULES, COLUMNS, OUT as RESULTS_CSV, evaluate_one

EVAL_ENVS = ["V2"]         # environment(s) to plot; add "V1" for a second set of charts
LEVELS = [2, 3]
ORDER = ["PPO V1", "PPO V2", "DDQN", "Heuristic"]     # bar order (groups from eval_all.MODELS)
OUT = "results_{mode}_level{level}_{env}.png"

# one color per method, the same on every graph
COLORS = {"PPO V1": "#8CA48F", "PPO V2": "#4A5A3A", "DDQN": "#C9B98F", "Heuristic": "#B0B0A8"}


def load_results():
    if not os.path.exists(RESULTS_CSV):
        return {}
    with open(RESULTS_CSV, newline="") as f:
        return {(r["file"], r["mode"], r["eval_env"], int(r["level"])): float(r["success"])
                for r in csv.DictReader(f)}


def get_success(results, group, entry, path, env, level):
    """Success rate from the CSV; evaluates (and saves) it first if it isn't there yet."""
    key = (path, entry["mode"], env, level)
    if key not in results:
        print(f"  evaluating {path} ({entry['mode']}) in {env} at level {level} ...")
        res = evaluate_one((group, entry["mode"], entry["trained"], env, path, level))
        if "error" in res:
            print("  skipped:", res["error"])
            return None
        new_file = not os.path.exists(RESULTS_CSV)
        with open(RESULTS_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if new_file:
                w.writeheader()
            w.writerow(res["row"])
        results[key] = res["row"]["success"]
    return results[key]


def bar_chart(mode, level, env, labels, means, dots):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    ax.bar(x, means, width=0.6, color=[COLORS.get(l, "#999999") for l in labels])
    for xi, rates in zip(x, dots):
        if len(rates) > 1:
            ax.scatter([xi] * len(rates), rates, color="white", edgecolor="black", zorder=3, s=30)
    for xi, m, rates in zip(x, means, dots):
        top = max([m] + rates)                       # label above the highest dot, not on top of it
        ax.text(xi, top + 0.03, f"{m:.0%}", ha="center", fontsize=12)
    ax.set_xticks(x, labels, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_ylabel("Success rate (100 test maps)")
    ax.set_title(f"{mode.capitalize()} steering, level {level} (evaluated in {env})",
                 loc="left", fontsize=13, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    fig.tight_layout()
    out = OUT.format(mode=mode, level=level, env=env)
    fig.savefig(out, dpi=200, transparent=True)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    results = load_results()
    for env in EVAL_ENVS:
        assert env in ENV_MODULES, f"unknown environment {env}"
        for level in LEVELS:
            for mode in ["pivot", "arc"]:
                print(f"\n--- {mode}, level {level}, evaluated in {env} ---")
                labels, means, dots = [], [], []
                for group in ORDER:
                    entry = next((e for e in MODELS.get(group, []) if e["mode"] == mode), None)
                    if entry is None:
                        continue
                    rates = []
                    for path in entry["files"]:
                        if path != "heuristic" and not os.path.exists(path):
                            print(f"  [missing] {path}")
                            continue
                        r = get_success(results, group, entry, path, env, level)
                        if r is not None:
                            rates.append(r)
                    if not rates:
                        continue
                    print(f"{group:10s} " + "  ".join(f"{r:.0%}" for r in rates)
                          + f"   mean {np.mean(rates):.1%}  ({len(rates)} seed{'s' if len(rates) > 1 else ''})")
                    labels.append(group); means.append(float(np.mean(rates))); dots.append(rates)
                bar_chart(mode, level, env, labels, means, dots)