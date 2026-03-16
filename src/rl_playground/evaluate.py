from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from rl_playground.agents.dqn import DQNAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained DQN checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--env-id", default="CartPole-v1")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--render-mode", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = gym.make(args.env_id, render_mode=args.render_mode)
    checkpoint = torch.load(Path(args.checkpoint), map_location=args.device)
    agent = DQNAgent.from_checkpoint(checkpoint, device=args.device)

    returns: list[float] = []
    for episode in range(1, args.episodes + 1):
        state, _ = env.reset(seed=episode)
        episode_return = 0.0
        for _ in range(args.max_steps):
            action = agent.select_action(np.asarray(state), epsilon=0.0)
            next_state, reward, terminated, truncated, _ = env.step(action)
            state = next_state
            episode_return += reward
            if terminated or truncated:
                break
        returns.append(episode_return)
        print(f"eval_episode={episode:03d} return={episode_return:7.2f}")

    env.close()
    print(f"mean_return={np.mean(returns):.2f} std_return={np.std(returns):.2f}")


if __name__ == "__main__":
    main()
