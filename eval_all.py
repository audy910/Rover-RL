
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import csv
import importlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

ENV_MODULES = {"V1": "rover_bullet_env_V1", "V2": "rover_bullet_env"}   # file names without .py

# group label -> mode, environment it was trained in, envs to evaluate in, model files (one per seed)
MODELS = {
    "PPO V1": [
        dict(mode="arc",   trained="V1", eval_in=["V2"],
             files=["runs/arc_seed0_PPO_h4.zip", "runs/arc_seed1_PPO_h4.zip", "runs/arc_seed2_PPO_h4.zip"]),
        dict(mode="pivot", trained="V1", eval_in=["V2"],
             files=["runs/pivot_seed0_PPO_h4.zip", "runs/pivot_seed1_PPO_h4.zip", "runs/pivot_seed2_PPO_h4.zip"]),
    ],
    "DDQN": [
        dict(mode="arc",   trained="V1", eval_in=["V2"],
             files=["runs/ddqn_arc_seed0_h4.zip", "runs/ddqn_arc_seed1_h4.zip", "runs/ddqn_arc_seed2_h4.zip"]),
        dict(mode="pivot", trained="V1", eval_in=["V2"],
             files=["runs/ddqn_pivot_seed0_h4.zip", "runs/ddqn_pivot_seed1_h4.zip", "runs/ddqn_pivot_seed2_h4.zip"]),
    ],
    "PPO V2": [
        dict(mode="arc",   trained="V2", eval_in=["V1", "V2"],
             files=["runs/arc_seed0_PPO_h4_adjustedRewardsSpeed.zip", "runs/arc_seed1_PPO_h4_adjustedRewardsSpeed.zip", "runs/arc_seed2_PPO_h4_adjustedRewardsSpeed.zip"]),
        dict(mode="pivot", trained="V2", eval_in=["V1", "V2"],
             files=["runs/pivot_seed0_PPO_h4_adjustedRewardsSpeed.zip", "runs/pivot_seed1_PPO_h4_adjustedRewardsSpeedFull.zip", "runs/pivot_seed2_PPO_h4_adjustedRewardsSpeed.zip"]),
    ],
    "Heuristic": [
        dict(mode="arc",   trained="-", eval_in=["V1", "V2"], files=["heuristic"]),
        dict(mode="pivot", trained="-", eval_in=["V1", "V2"], files=["heuristic"]),
    ],
}
LEVELS = [0, 1, 2, 3]
EPISODES = 100
SEED_START = 1000          # same test maps as evaluate.py (seeds 1000-1099)
WORKERS = 6                # evaluations run in parallel; lower it if the laptop struggles
OUT = "eval_results.csv"
SUMMARY = "eval_summary.csv"

METRICS = ["success", "collision", "hit_static", "hit_moving", "off_path", "tipped", "timeout",
           "path_efficiency", "mean_steps"]
COLUMNS = ["group", "mode", "trained_env", "eval_env", "file", "level", "episodes"] + METRICS


def evaluate_one(job):
    """Run EPISODES test maps for one model, one env version, one level. Returns a result row."""
    import warnings
    warnings.filterwarnings("ignore")
    group, mode, trained, eval_env, path, level = job
    env_mod = importlib.import_module(ENV_MODULES[eval_env])
    if path == "heuristic":
        from baselines import heuristic_policy
        policy, history = heuristic_policy, 1
    else:
        from evaluate import load_model
        model = load_model(path)
        history = model.observation_space.shape[0] // 55
        if model.action_space.n > len(env_mod.ARC_TABLE):
            return dict(job=job, error=f"model has {model.action_space.n} actions, {eval_env} has "
                                       f"{len(env_mod.ARC_TABLE)}")
        policy = lambda obs: int(model.predict(obs, deterministic=True)[0])

    env = env_mod.RoverBulletEnv(mode=mode, level=level, history=history)
    infos = []
    for i in range(EPISODES):
        obs, _ = env.reset(seed=SEED_START + i, options={"level": level})
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(policy(obs))
            done = term or trunc
        infos.append(info)
    env.close()

    def mean(key):
        return float(np.mean([r.get(key, 0.0) for r in infos]))
    effs = [r["path_efficiency"] for r in infos if r["is_success"]]
    row = dict(group=group, mode=mode, trained_env=trained, eval_env=eval_env, file=path,
               level=level, episodes=EPISODES,
               success=mean("is_success"), collision=mean("collision"), hit_static=mean("hit_static"),
               hit_moving=mean("hit_moving"), off_path=mean("off_path"), tipped=mean("tipped"),
               timeout=mean("timeout"), path_efficiency=float(np.mean(effs)) if effs else 0.0,
               mean_steps=mean("episode_steps"))
    return dict(job=job, row=row)


def done_jobs():
    """Jobs already in the CSV (so a rerun picks up where it stopped)."""
    if not os.path.exists(OUT):
        return set()
    with open(OUT, newline="") as f:
        return {(r["group"], r["mode"], r["trained_env"], r["eval_env"], r["file"], int(r["level"]))
                for r in csv.DictReader(f)}


def write_summary():
    with open(OUT, newline="") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        key = (r["group"], r["mode"], r["eval_env"], int(r["level"]))
        groups.setdefault(key, []).append(r)
    with open(SUMMARY, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "mode", "eval_env", "level", "seeds"] + METRICS)
        for key in sorted(groups):
            rs = groups[key]
            w.writerow(list(key) + [len(rs)] + [round(float(np.mean([float(r[m]) for r in rs])), 4)
                                                for m in METRICS])
    print(f"saved {SUMMARY} (mean over seeds)")


if __name__ == "__main__":
    finished = done_jobs()
    jobs = []
    for group, entries in MODELS.items():
        for e in entries:
            for path in e["files"]:
                if path != "heuristic" and not os.path.exists(path):
                    print(f"[skip] file not found: {path}")
                    continue
                for eval_env in e["eval_in"]:
                    for level in LEVELS:
                        job = (group, e["mode"], e["trained"], eval_env, path, level)
                        if job not in finished:
                            jobs.append(job)
    print(f"{len(jobs)} evaluations to run ({len(finished)} already in {OUT})")

    new_file = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futures = [pool.submit(evaluate_one, job) for job in jobs]
            for n, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                group, mode, _, eval_env, path, level = res["job"]
                if "error" in res:
                    print(f"[{n}/{len(jobs)}] skipped {path} in {eval_env}: {res['error']}")
                    continue
                writer.writerow(res["row"])
                f.flush()                                  # saved even if the script stops later
                print(f"[{n}/{len(jobs)}] {group:10s} {mode:5s} eval {eval_env} level {level}  "
                      f"success {res['row']['success']:.0%}  ({os.path.basename(path)})")
    write_summary()