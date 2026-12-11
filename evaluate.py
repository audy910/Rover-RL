import fractions
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import numpy as np


def get_env(sim):
    if sim == "bullet":
        from rover_bullet_env import RoverBulletEnv, LEVELS
        return RoverBulletEnv, LEVELS
    from rover_env import RoverEnv, LEVELS
    return RoverEnv, LEVELS


def load_model(path):
    import zipfile, json
    from stable_baselines3 import PPO, DQN
    with zipfile.ZipFile(path) as z:
        data = json.loads(z.read("data"))
    algo = DQN if "target_update_interval" in data else PPO     # only DQN saves this setting
    print(f"loading {path} as {algo.__name__}")
    return algo.load(path, device="cpu")


def run_level(env, model, level, args, frames):
    results = []
    all_actions = []
    for i in range(args.episodes):
        obs, _ = env.reset(seed=args.seed_start + i, options={"level": level})
        record = args.gif and i < args.gif_episodes
        done = False
        while not done:
            if model is None:
                action = env.action_space.sample()
            elif callable(model):
                action = model(obs)
            else:
                action, _ = model.predict(obs, deterministic=True)
            all_actions.append(action)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            if record:
                frames.append(env.render())
        results.append(info)

    def mean(key):
        return float(np.mean([r.get(key, 0.0) for r in results]))

    effs = [r["path_efficiency"] for r in results if r["is_success"]]
    print(f"\n{args.model} | sim={args.sim} | mode={args.mode} | level={level} | "
          f"noise={not args.no_noise} | {args.episodes} episodes")
    print(f"  success rate      {mean('is_success'):.3f}")
    print(f"  collision rate    {mean('collision'):.3f}")
    if "hit_moving" in results[0]:
        print(f"    hit static      {mean('hit_static'):.3f}")
        print(f"    hit moving      {mean('hit_moving'):.3f}")
    if "off_path" in results[0]:
        print(f"  off-path rate     {mean('off_path'):.3f}")
        print(f"  tipped over       {mean('tipped'):.3f}")
    print(f"  timeout rate      {mean('timeout'):.3f}")
    print(f"  path efficiency   {np.mean(effs) if effs else 0.0:.3f}  (successful episodes)")
    print(f"  mean steps        {mean('episode_steps'):.1f}")
    counts = np.bincount(all_actions,minlength=env.action_space.n)
    fractions = counts /counts.sum() if counts.sum() > 0 else np.zeros_like(counts)
    print(f"  actions taken    "+ ", ".join(f"{a}:{f:.3f}" for a, f in enumerate(fractions)) )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim", choices=["bullet", "2d"], default="bullet")
    p.add_argument("--model", required=True,
                   help="path to .zip, 'random', or 'heuristic' (hand-written driver, bullet only)")
    p.add_argument("--mode", choices=["arc", "pivot"], required=True)
    p.add_argument("--level", default=None, help="level number, or 'all' (default: hardest)")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed_start", type=int, default=1000, help="held-out map seeds")
    p.add_argument("--no_noise", action="store_true")
    p.add_argument("--gif", default=None, help="save the first few episodes as a GIF")
    p.add_argument("--gif_episodes", type=int, default=3)
    args = p.parse_args()

    env_cls, levels = get_env(args.sim)
    if args.level is None:
        eval_levels = [max(levels)]
    elif args.level == "all":
        eval_levels = sorted(levels)
    else:
        eval_levels = [int(args.level)]

    model = None
    if args.model == "heuristic":
        if args.sim != "bullet":
            raise SystemExit("the heuristic baseline needs --sim bullet")
        from baselines import heuristic_policy
        model = heuristic_policy
    elif args.model != "random":
        model = load_model(args.model)

    kwargs = dict(mode=args.mode, level=eval_levels[0], noise=not args.no_noise,
                  render_mode="rgb_array" if args.gif else None)
    env = env_cls(**kwargs)
    if hasattr(model, "observation_space") and args.sim == "bullet":
        # a model trained with history=N expects N stacked frames
        model_dim, frame_dim = model.observation_space.shape[0], env.observation_space.shape[0]
        if model_dim != frame_dim and model_dim % frame_dim == 0:
            env.close()
            env = env_cls(history=model_dim // frame_dim, **kwargs)
            print(f"model uses history={model_dim // frame_dim} (stacked frames)")
    if hasattr(model, "observation_space") and model.observation_space.shape != env.observation_space.shape:
        raise SystemExit(f"model expects obs {model.observation_space.shape} but the "
                         f"{args.sim} env gives {env.observation_space.shape}; "
                         f"was it trained with a different --sim?")

    frames = []
    for level in eval_levels:
        run_level(env, model, level, args, frames)

    if args.gif and frames:
        import imageio
        imageio.mimsave(args.gif, frames, duration=200, loop=0)   # 200 ms per frame
        print(f"\nsaved {args.gif}")
    env.close()


if __name__ == "__main__":
    main()