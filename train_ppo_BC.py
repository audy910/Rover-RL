import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # Windows conda: allow the duplicate OpenMP runtime

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from rover_bullet_env import RoverBulletEnv

MODE = "pivot"          # "pivot" or "arc"
SEED = 1
STEPS = 1000000
USE_BC = False          # start from the heuristic (behavior cloning), then PPO fine-tunes
HISTORY = 4             # stack the last 4 observations so the model can see how things move
RUN = f"{MODE}_seed{SEED}_PPO" + ("_bc" if USE_BC else "") + f"_h{HISTORY}" + ("_adjustedRewards_just3")


class Curriculum(BaseCallback):
    def __init__(self, max_level=3, window=200, threshold=0.95, max_steps_per_level=700_000):
        super().__init__()
        self.max_level = max_level
        self.window = window                  # judge the level on this many recent episodes
        self.threshold = threshold            # success needed to leave level 0; 0.2 less per level after
        self.max_steps_per_level = max_steps_per_level   # move up anyway if a level takes this long
        self.level = 0
        self.level_start = 0                  # timestep when the current level started
        self.results = []                     # (success, hit_moving, off_path) per finished episode

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "is_success" in info:
                self.results.append((info["is_success"], info["hit_moving"], info["off_path"]))

        recent = np.array(self.results[-self.window:]) if self.results else np.zeros((1, 3))
        success = recent[:, 0].mean()

        # 0.95 to leave level 0, 0.85 to leave level 1, 0.65 to leave level 2
        needed = self.threshold - 0.1 * self.level
        passed = len(self.results) >= self.window and success >= needed
        too_long = self.num_timesteps - self.level_start >= self.max_steps_per_level
        if self.level < self.max_level and (passed or too_long):
            self.level += 1
            self.training_env.env_method("set_level", self.level)   # applies at each env's next reset
            self.results = []
            self.level_start = self.num_timesteps
            print(f"\n>>> step {self.num_timesteps}: moving to level {self.level} "
                  f"({'success ' + format(success, '.2f') if passed else 'time limit'})\n")

        self.logger.record("curriculum/level", self.level)
        self.logger.record("curriculum/success_rate", success)
        self.logger.record("curriculum/hit_moving_rate", recent[:, 1].mean())
        self.logger.record("curriculum/off_path_rate", recent[:, 2].mean())
        return True                           


if __name__ == "__main__":          
    env = make_vec_env(RoverBulletEnv, n_envs=8,
                       seed=SEED * 100,          
                       vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(mode=MODE, level=3, history=HISTORY))
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.99)

    model = PPO("MlpPolicy", env,
                n_steps=1024,            # x 8 envs = 8192 samples per update 
                batch_size=512,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                learning_rate=3e-4,
                policy_kwargs=dict(net_arch=[128, 128]),
                tensorboard_log="runs",
                seed=SEED,
                device="cpu",
                verbose=1)

    if USE_BC:
        from bc_pretrain import collect_demos, pretrain
        print("collecting heuristic demonstrations...")
        demos = collect_demos(MODE, episodes_per_level=150, history=HISTORY)
        pretrain(model, demos, epochs=10, normalized_rewards=True)
    curriculum = Curriculum() 
    curriculum.level = 3
    checkpoint = CheckpointCallback(save_freq=250_000 // 8,      # ~every 250k total steps
                                    save_path=f"runs/{RUN}_ckpt", name_prefix="ckpt")
    try:
        model.learn(total_timesteps=STEPS, callback=CallbackList([curriculum, checkpoint]),
                    tb_log_name=RUN)
    finally:
        model.save(f"runs/{RUN}")      
        print(f"saved runs/{RUN}.zip")