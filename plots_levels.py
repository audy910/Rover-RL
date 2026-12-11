
import importlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

ENV_MODULE = "rover_bullet_env_V1"   # or "rover_bullet_env_V1"
SEEDS = {0: 1000, 1: 1001, 2: 1002, 3:1003}  # map seed per level: change one to get a different example
MODE = "pivot"
OUT = "levels_2d_V1_evaluationSeed.png"
TITLE = "Example maps for each curriculum level - V1 Evaluation Seeds"

env_mod = importlib.import_module(ENV_MODULE)
COLORS = env_mod.COLORS


def draw_level(ax, env, level):
    env.reset(seed=SEEDS[level], options={"level": level})
    W = env.W
    ax.imshow(env.mask.T, origin="lower", extent=[0, W, 0, W],
              cmap=ListedColormap(["#a9c88f", "#cfcfca"]), interpolation="nearest")
    for st in env.sticks:                                   # sticks: thin brown lines
        d = 0.5 * st["length"] * np.array([np.cos(st["yaw"]), np.sin(st["yaw"])])
        a, b = st["pos"] - d, st["pos"] + d
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#6b4a22", lw=1.2)
    for o in env.statics + env.movers:                      # objects: their cylinders
        for x, y, r in env._obj_circles(o):
            ax.add_patch(Circle((x, y), r, color=COLORS[o["kind"]][:3]))
    for m in env.movers:                                    # movers: arrow = direction and speed
        tip = m["pos"] + 1.2 * max(m["speed"], 0.8) * np.array([np.cos(m["yaw"]), np.sin(m["yaw"])])
        ax.annotate("", xy=tip, xytext=m["pos"], arrowprops=dict(arrowstyle="->", color="k", lw=1.2))
    route = np.vstack([env.start[None], env.waypoints])     # planned route: start -> waypoints -> goal
    ax.plot(route[:, 0], route[:, 1], ls="--", color="#555555", lw=1)
    for i, w in enumerate(env.waypoints):
        last = i == len(env.waypoints) - 1
        ax.add_patch(Circle(w, env.goal_r if last else 0.25,
                            color="#2e9e44" if last else "#f2c230", alpha=0.85, zorder=5))
    c, s = np.cos(env.start_yaw), np.sin(env.start_yaw)     # rover: blue box at the start, true size x2
    L, Wd = env.length, env.width
    corners = np.array([[L, Wd], [L, -Wd], [-L, -Wd], [-L, Wd]])     # doubled so it's visible
    ax.add_patch(Polygon(env.start + corners @ np.array([[c, s], [-s, c]]), color="#1f5fbf", zorder=6))

    pts = np.argwhere(env.mask) * env.grid_res              # zoom to the paths, square view
    lo, hi = pts.min(0) - 1.5, pts.max(0) + 1.5
    mid, half = (lo + hi) / 2, min((hi - lo).max() / 2, W / 2)
    mid = np.clip(mid, half, W - half)                      # keep the view inside the world
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    n_move = len(env.movers)
    ax.set_title(f"Level {level}: {len(env.statics)} static, {n_move} moving", fontsize=11)
    # 5 m scale bar
    x0, y0 = mid[0] - half + 0.8, mid[1] - half + 0.8
    ax.plot([x0, x0 + 5], [y0, y0], color="k", lw=2)
    ax.text(x0 + 2.5, y0 + 0.4, "5 m", ha="center", fontsize=8)


if __name__ == "__main__":
    env = env_mod.RoverBulletEnv(mode=MODE, level=0, noise=False)
    fig, axes = plt.subplots(2, 2, figsize=(9, 10.2), gridspec_kw=dict(hspace=0.18, wspace=0.08))
    for level, ax in zip(range(4), axes.ravel()):
        draw_level(ax, env, level)
    env.close()

    legend = [Line2D([], [], marker="o", ls="", color=COLORS["person"][:3], label="Person"),
              Line2D([], [], marker="o", ls="", color=COLORS["bike"][:3], label="Bike / cyclist"),
              Line2D([], [], marker="o", ls="", color=COLORS["scooter"][:3], label="Scooter / rider"),
              Line2D([], [], marker="o", ls="", color=COLORS["post"][:3], label="Post"),
              Line2D([], [], marker="o", ls="", color=COLORS["tree"][:3], label="Tree"),
              Line2D([], [], color="#6b4a22", lw=1.5, label="Stick"),
              Line2D([], [], marker="s", ls="", color="#1f5fbf", label="Rover start (2x size)"),
              Line2D([], [], marker="o", ls="", color="#f2c230", label="Waypoint"),
              Line2D([], [], marker="o", ls="", color="#2e9e44", label="Goal"),
              Line2D([], [], color="k", lw=1, marker=">", markersize=4, label="Moving (direction)")]
    fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(TITLE, fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.1)
    fig.savefig(OUT, dpi=200)
    print("saved", OUT)