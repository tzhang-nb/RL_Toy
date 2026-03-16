from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
import torch

from rl_playground.agents.dqn import DQNAgent, DQNConfig
from rl_playground.replay_buffer import ReplayBuffer
from rl_playground.utils.io import dump_json, ensure_dir, plot_returns, write_metrics_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DQN agent on a Gymnasium env.")
    parser.add_argument("--env-id", default="CartPole-v1")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--buffer-size", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--run-dir", default="runs")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def linear_epsilon(step: int, start: float, end: float, decay: int) -> float:
    progress = min(step / max(decay, 1), 1.0)
    return start + (end - start) * progress


def moving_avg(values: list[float], window: int = 20) -> list[float]:
    history: deque[float] = deque(maxlen=window)
    averages: list[float] = []
    for value in values:
        history.append(value)
        averages.append(sum(history) / len(history))
    return averages


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    env = gym.make(args.env_id)
    env.action_space.seed(args.seed)
    initial_state, _ = env.reset(seed=args.seed)

    if not isinstance(env.action_space, gym.spaces.Discrete):
        raise ValueError("This repo currently supports only discrete action spaces.")

    state_dim = int(np.asarray(initial_state).shape[0])
    action_dim = int(env.action_space.n)

    agent = DQNAgent(
        DQNConfig(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=args.hidden_dim,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            tau=args.tau,
            device=args.device,
        )
    )
    buffer = ReplayBuffer(args.buffer_size)

    run_name = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{args.env_id}"
    run_dir = ensure_dir(Path(args.run_dir) / run_name)
    checkpoint_dir = ensure_dir(run_dir / "checkpoints")
    dump_json(run_dir / "config.json", vars(args))

    returns: list[float] = []
    metrics_rows: list[dict[str, object]] = []
    best_return = float("-inf")
    global_step = 0

    for episode in range(1, args.episodes + 1):
        state, _ = env.reset(seed=args.seed + episode)
        episode_return = 0.0
        losses: list[float] = []

        for _ in range(args.max_steps):
            epsilon = linear_epsilon(
                global_step,
                args.epsilon_start,
                args.epsilon_end,
                args.epsilon_decay,
            )
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            buffer.add(state, action, reward, next_state, done)
            state = next_state
            episode_return += reward
            global_step += 1

            if len(buffer) >= max(args.batch_size, args.warmup_steps):
                loss = agent.update(buffer.sample(args.batch_size))
                losses.append(loss)

            if done:
                break

        returns.append(episode_return)
        avg_returns = moving_avg(returns)
        avg_loss = float(np.mean(losses)) if losses else 0.0

        metrics_rows.append(
            {
                "episode": episode,
                "return": round(episode_return, 4),
                "moving_avg_20": round(avg_returns[-1], 4),
                "epsilon": round(epsilon, 4),
                "avg_loss": round(avg_loss, 6),
            }
        )

        if episode_return > best_return:
            best_return = episode_return
            torch.save(agent.state_dict(), checkpoint_dir / "best.pt")

        if episode % 10 == 0 or episode == 1:
            print(
                f"episode={episode:04d} return={episode_return:7.2f} "
                f"avg20={avg_returns[-1]:7.2f} epsilon={epsilon:0.3f} loss={avg_loss:0.4f}"
            )

    torch.save(agent.state_dict(), checkpoint_dir / "last.pt")
    write_metrics_csv(run_dir / "metrics.csv", metrics_rows)
    plot_returns(run_dir / "curve.png", returns, moving_avg(returns))
    env.close()

    print(f"Training finished. Artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
