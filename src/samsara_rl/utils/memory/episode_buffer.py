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
        src_buffer_length = buffer.curr_index
        src_rewards = buffer.past_rewards()
        src_actions = buffer.past_actions()
        src_states = buffer.past_states()

        idx = torch.tensor([
            (self.current() + x) % self.memory_size
            for x in range(0, src_buffer_length)
        ])

        self.rewards[idx] = src_rewards[:-1]
        self.actions[idx] = src_actions[:-1]
        self.states[idx] = src_states[:-1]
        self.curr_index += len(idx)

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

    def sample(
        self, batch_size: int, idx: Any = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        random_indices = (
            self.random_generator.choice(
                min(self.curr_index, self.memory_size), size=batch_size, replace=False
            )
            if idx is None
            else idx
        )

        return (
            torch.from_numpy(self.states[random_indices]),
            torch.tensor(self.actions[random_indices]),
            torch.tensor(self.rewards[random_indices]),
        )
