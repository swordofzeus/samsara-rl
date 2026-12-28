from typing import Any

import numpy as np
import torch

from samsara_rl.utils.memory.episode_buffer import EpisodeBuffer
from samsara_rl.utils.memory.memory import Memory


class TransitionBuffer(EpisodeBuffer):
    def __init__(
        self,
        observation_space: int,
        action_space: int,
        memory_size: int = 1000,
        dtype: np.dtype | None = None,
    ) -> None:
        super().__init__(observation_space, action_space, memory_size, dtype=dtype)
        self.state_prime = np.zeros(self.states.shape, dtype=dtype)
        self.is_terminal = np.zeros(self.memory_size, dtype=bool)

    def record(  # type: ignore[override]
        self,
        s: Any,
        action: Any,
        reward: float,
        s_prime: Any,
        is_terminal: bool = False,
    ) -> None:
        self.state_prime[self.current()] = s_prime
        self.is_terminal[self.current()] = is_terminal
        super().record(s, action, reward)

    def sample(  # type: ignore[override]
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        random_indices = self.random_generator.choice(
            min(self.curr_index, self.memory_size), size=batch_size, replace=False
        )
        state, action, reward = super().sample(batch_size, random_indices)
        return (
            state,
            action,
            reward,
            torch.tensor(self.state_prime[random_indices]),
            torch.tensor(self.is_terminal[random_indices]),
        )
