import os


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from rover_bullet_env import RoverBulletEnv
from train_ppo_BC import Curriculum

MODE = "pivot"          # "pivot" or "arc"
SEED = 2
STEPS = 1000000
HISTORY = 4             # stack the last 4 observations so the model can see how things move
RUN = f"ddqn_{MODE}_seed{SEED}_h{HISTORY}"
5
class doubleDQN(DQN):
    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            

            with torch.no_grad():
                next_actions = self.policy.q_net(replay_data.next_observations).argmax(dim=1, keepdim=True)
                next_q_values = torch.gather(self.policy.q_net_target(replay_data.next_observations), 1, next_actions)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

            current_q_values = torch.gather(self.policy.q_net(replay_data.observations), 1, replay_data.actions.long())
            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())
            # Optimize the policy
            self.policy.optimizer.zero_grad()
            loss.backward()
            # Clip gradient norm
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))
    
if __name__ == "__main__":          
    env = make_vec_env(RoverBulletEnv, n_envs=8,
                       seed=SEED * 100,         
                       vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(mode=MODE, history=HISTORY))
    model = doubleDQN("MlpPolicy", env,
                learning_starts=10_000,
                buffer_size=100_000,
                batch_size=256,
                learning_rate=1e-4,
                train_freq=1,
                gradient_steps=2,
                target_update_interval=1000,
                exploration_fraction=0.1,
                exploration_final_eps=0.02,
                policy_kwargs=dict(net_arch=[128, 128]),
                tensorboard_log="runs",
                device = "cpu",
                verbose=1,
                seed=SEED)
    curriculum = Curriculum(max_level=3, window=200, threshold=0.95, max_steps_per_level=500_000)
    checkpoint = CheckpointCallback(save_freq=250_000 // 8, save_path=f"runs/{RUN}_ckpt",
                                    name_prefix=f"{RUN}")
    try:
        model.learn(total_timesteps=STEPS, callback=CallbackList([curriculum, checkpoint]), tb_log_name=RUN)
    finally:
        model.save(f"runs/{RUN}")
        print(f"saved runs/{RUN}.zip")
        env.close()