# RL Playground

一个可以直接拿来玩的强化学习小仓库，先聚焦在 `CartPole-v1 + DQN`，目标是：

- 快速开始训练和评估
- 代码尽量短，但结构清晰
- 方便你后面继续加别的算法和环境

## 功能

- PyTorch 实现的 DQN
- 经验回放 + target network
- 训练指标自动落盘
- 保存 best / last checkpoint
- 训练结束自动画回报曲线
- 单元测试覆盖 replay buffer 的核心行为

## 目录

```text
rl-playground/
├── pyproject.toml
├── README.md
├── src/rl_playground/
│   ├── agents/dqn.py
│   ├── evaluate.py
│   ├── replay_buffer.py
│   ├── train.py
│   └── utils/io.py
└── tests/test_replay_buffer.py
```

## 快速开始

```bash
cd "/Users/tongzhang/Desktop/My Research/Code/rl-playground"
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

开始训练：

```bash
rl-train --episodes 300
```

或者直接运行模块：

```bash
python -m rl_playground.train --episodes 300 --hidden-dim 128
```

评估一个 checkpoint：

```bash
rl-eval --checkpoint runs/<run-name>/checkpoints/best.pt --episodes 10
```

## 输出内容

每次训练都会在 `runs/<timestamp>-<env>` 下生成：

- `config.json`: 本次训练配置
- `metrics.csv`: 每个 episode 的回报、移动平均、epsilon
- `curve.png`: 回报曲线
- `checkpoints/best.pt`: 最优模型
- `checkpoints/last.pt`: 最后一个模型

## 参数示例

```bash
rl-train \
  --env-id CartPole-v1 \
  --episodes 400 \
  --batch-size 128 \
  --buffer-size 50000 \
  --learning-rate 1e-3 \
  --epsilon-decay 12000
```

## 后续怎么扩展

- 加 `LunarLander-v2` 或 `Acrobot-v1`
- 把 DQN 换成 Double DQN / Dueling DQN
- 增加 tensorboard
- 增加 notebook 可视化训练过程

如果你想，我下一步可以继续帮你加：

1. `PPO`
2. `Double DQN`
3. `Jupyter notebook demo`
4. `TensorBoard`
