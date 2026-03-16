from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def dump_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_metrics_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_returns(path: Path, returns: list[float], moving_average: list[float]) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(returns, label="episode_return", alpha=0.7)
    plt.plot(moving_average, label="moving_avg_20", linewidth=2)
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("Training Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
