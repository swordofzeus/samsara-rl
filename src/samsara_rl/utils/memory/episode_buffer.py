from typing import Any

import numpy as np
import torch

from samsara_rl.utils.memory.memory import Memory


class EpisodeBuffer(Memory):
    def __init__(
        self,
        observation_space: int,
        action_space: int,
        memory_size: int = 1000,
        dtype: np.dtype | None = None,
    ) -> None:
        super().__init__(observation_space, action_space, memory_size, dtype=dtype)
        self.random_generator = np.random.default_rng()

    def copy(self, buffer: "EpisodeBuffer") -> None:
        count = buffer.curr_index
        idx = np.array([(self.current() + x) % self.memory_size for x in range(count)])
        self.states[idx] = buffer.states[:count]
        self.actions[idx] = buffer.actions[:count]
        self.rewards[idx] = buffer.rewards[:count]
        self.curr_index += count

    def reset(self) -> None:
        self.curr_index = 0
        self.states.fill(0)
        self.actions.fill(0)
        self.rewards.fill(0)

    def current(self) -> int:
        return self.curr_index % self.memory_size

    def previous(self) -> int:
        return self.curr_index % self.memory_size - 1

    def update(self, s: Any, action: Any, reward: Any, idx: list[int]) -> None:
        if s is not None:
            self.states[idx] = s
        if reward is not None:
            self.rewards[idx] = reward
        if action is not None:
            self.actions[idx] = action

    def record(self, state: Any, action: Any, reward: float) -> None:
        self.states[self.current()] = state
        self.rewards[self.current()] = reward
        self.actions[self.current()] = action
        self.curr_index += 1

    def next(self, index: int) -> int:
        return index % self.memory_size

    def sample(self, batch_size: int, idx: Any = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        random_indices = (
            self.random_generator.choice(min(self.curr_index, self.memory_size), size=batch_size, replace=False)
            if idx is None
            else idx
        )

        return (
            torch.from_numpy(self.states[random_indices]),
            torch.tensor(self.actions[random_indices]),
            torch.tensor(self.rewards[random_indices]),
        )
