"""
bc_pretrain.py — start PPO from the hand-written heuristic (behavior cloning)

    from bc_pretrain import collect_demos, pretrain
    demos = collect_demos(MODE, episodes_per_level=150, history=HISTORY)
    pretrain(model, demos)          # then model.learn(...) as usual

1. collect_demos: run the heuristic (baselines.py) on random maps at every level
   and record (observation, action, discounted return) for every step.
2. pretrain: train the PPO network on those demos before RL starts:
     - policy: cross-entropy, so it picks the heuristic's action
     - value:  regress to the returns the heuristic got, so PPO's first
               advantage estimates aren't garbage (otherwise early PPO updates
               tend to wreck the cloned policy)
Then PPO fine-tunes from there and can learn things the heuristic can't
(like dodging people), using the lidar the heuristic ignores.
"""

import numpy as np
import torch
import torch.nn.functional as F

from baselines import heuristic_policy
from rover_bullet_env import RoverBulletEnv, LEVELS


def collect_demos(mode, episodes_per_level=150, gamma=0.99, seed_start=50_000, history=1):
    obs_list, act_list, ret_list = [], [], []
    env = RoverBulletEnv(mode=mode, history=history)
    for level in LEVELS:
        successes = 0
        for ep in range(episodes_per_level):
            obs, _ = env.reset(seed=seed_start + 1000 * level + ep, options={"level": level})
            ep_obs, ep_act, ep_rew = [], [], []
            while True:
                action = heuristic_policy(obs)
                ep_obs.append(obs)
                ep_act.append(action)
                obs, reward, term, trunc, info = env.step(action)
                ep_rew.append(reward)
                if term or trunc:
                    break
            successes += info["is_success"]
            # discounted return from each step to the end of the episode
            ret, rets = 0.0, []
            for r in reversed(ep_rew):
                ret = r + gamma * ret
                rets.append(ret)
            obs_list += ep_obs
            act_list += ep_act
            ret_list += rets[::-1]
        print(f"  demos level {level}: {episodes_per_level} episodes, heuristic success "
              f"{successes / episodes_per_level:.0%}")
    env.close()
    return (np.array(obs_list, dtype=np.float32), np.array(act_list, dtype=np.int64),
            np.array(ret_list, dtype=np.float32))


def pretrain(model, demos, epochs=10, batch_size=256, lr=1e-3, value_weight=0.5, normalized_rewards=False):

    obs, acts, rets = demos
    if normalized_rewards:
        rets = rets / (rets.std() + 1e-8)
    obs, acts, rets = (torch.as_tensor(x, device=model.device) for x in (obs, acts, rets))
    policy = model.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    policy.set_training_mode(True)
    n = len(obs)
    for epoch in range(epochs):
        perm = torch.randperm(n, device=model.device)
        total, correct = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            values, log_prob, _ = policy.evaluate_actions(obs[idx], acts[idx])
            loss = -log_prob.mean() + value_weight * F.mse_loss(values.flatten(), rets[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
            with torch.no_grad():
                pred = policy.get_distribution(obs[idx]).distribution.probs.argmax(dim=1)
                correct += (pred == acts[idx]).sum().item()
        print(f"  BC epoch {epoch + 1}/{epochs}: loss {total / n:.3f}, "
              f"matches heuristic on {correct / n:.1%} of steps")
    policy.set_training_mode(False)