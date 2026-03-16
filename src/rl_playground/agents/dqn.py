from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np
import torch
from torch import nn

from rl_playground.replay_buffer import TransitionBatch


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


@dataclass
class DQNConfig:
    state_dim: int
    action_dim: int
    hidden_dim: int = 128
    learning_rate: float = 1e-3
    gamma: float = 0.99
    tau: float = 0.01
    device: str = "cpu"


class DQNAgent:
    def __init__(self, config: DQNConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.policy_net = QNetwork(
            config.state_dim, config.action_dim, config.hidden_dim
        ).to(self.device)
        self.target_net = QNetwork(
            config.state_dim, config.action_dim, config.hidden_dim
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.policy_net.parameters(), lr=config.learning_rate
        )
        self.loss_fn = nn.SmoothL1Loss()

    def select_action(self, state: np.ndarray, epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randrange(self.config.action_dim)
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def update(self, batch: TransitionBatch) -> float:
        states = torch.as_tensor(batch.states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch.actions, dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(batch.rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(
            batch.next_states, dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(batch.dones, dtype=torch.float32, device=self.device)

        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1).values
            target_q = rewards + self.config.gamma * next_q * (1.0 - dones)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.soft_update()
        return float(loss.item())

    def soft_update(self) -> None:
        tau = self.config.tau
        with torch.no_grad():
            for target_param, policy_param in zip(
                self.target_net.parameters(), self.policy_net.parameters()
            ):
                target_param.data.mul_(1.0 - tau).add_(policy_param.data, alpha=tau)

    def state_dict(self) -> dict[str, object]:
        return {
            "config": self.config.__dict__,
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    @classmethod
    def from_checkpoint(
        cls, checkpoint: dict[str, object], device: str | None = None
    ) -> "DQNAgent":
        config_data = dict(checkpoint["config"])
        if device is not None:
            config_data["device"] = device
        config = DQNConfig(**config_data)
        agent = cls(config)
        agent.policy_net.load_state_dict(checkpoint["policy_net"])
        agent.target_net.load_state_dict(checkpoint["target_net"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        return agent
