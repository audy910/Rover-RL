import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList
from rover_bullet_env import RoverBulletEnv
from train_ppo_BC import Curriculum

# ---- fill these in --------------------------------------------------------
CHECKPOINT = "runs/pivot_seed1_PPO_h4_adjustedRewards&Speed_ckpt/ckpt_750000_steps.zip"
LEVEL = 3              # curriculum level the run was on at that checkpoint (see curriculum/level in TensorBoard)
MODE = "pivot"
SEED = 1
HISTORY = 4
STEPS = 1_000_000      # the run's original total; it trains only the steps that are left
RUN = "pivot_seed1_PPO_h4_adjustedRewards&Speed"   # same name, so the TensorBoard curves line up
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    env = make_vec_env(RoverBulletEnv, n_envs=8,
                       seed=SEED * 100 + 50,     # new map stream, so it doesn't replay the maps from the start
                       vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(mode=MODE, level=LEVEL, history=HISTORY))
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.99)

    model = PPO.load(CHECKPOINT, env=env, device="cpu", tensorboard_log="runs")
    done = model.num_timesteps
    print(f"resuming {CHECKPOINT} at {done:,} steps, level {LEVEL}")

    curriculum = Curriculum()
    curriculum.level = LEVEL          # carry on from the same level ...
    curriculum.level_start = done     # ... with the level's time limit counted from now

    checkpoint = CheckpointCallback(save_freq=250_000 // 8, save_path=f"runs/{RUN}_ckpt", name_prefix="ckpt")
    try:
        model.learn(total_timesteps=STEPS - done, callback=CallbackList([curriculum, checkpoint]),
                    tb_log_name=RUN, reset_num_timesteps=False)
    finally:
        model.save(f"runs/{RUN}")
        print(f"saved runs/{RUN}.zip")
        env.close()