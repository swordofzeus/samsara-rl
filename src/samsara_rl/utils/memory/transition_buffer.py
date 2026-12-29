from typing import Any

import numpy as np
import torch

from samsara_rl.utils.memory.episode_buffer import EpisodeBuffer


class TransitionBuffer(EpisodeBuffer):
    """Circular buffer that stores full (S, A, R, S', terminal) transitions.

    Extends ``EpisodeBuffer`` with next-state and terminal-flag arrays,
    used by DQN-family agents for experience replay.

    Args:
        observation_space: Dimensionality of a single observation.
        action_space: Dimensionality of a single action.
        memory_size: Maximum number of transitions the buffer can hold.
        state_dtype: NumPy dtype for the states and next-states arrays.
        action_dtype: NumPy dtype for the actions array.
        reward_dtype: NumPy dtype for the rewards array.
    """

    def __init__(
        self,
        observation_space: int,
        action_space: int,
        memory_size: int = 1000,
        state_dtype: Any = np.float64,
        action_dtype: Any = np.float64,
        reward_dtype: Any = np.float64,
    ) -> None:
        super().__init__(
            observation_space,
            action_space,
            memory_size,
            state_dtype=state_dtype,
            action_dtype=action_dtype,
            reward_dtype=reward_dtype,
        )
        self.state_prime = np.zeros(self.states.shape, dtype=state_dtype)
        self.is_terminal = np.zeros(self.memory_size, dtype=bool)

    def record(  # type: ignore[override]
        self,
        s: Any,
        action: Any,
        reward: float,
        s_prime: Any,
        is_terminal: bool = False,
    ) -> None:
        """Record a single (S, A, R, S', terminal) transition.

        Args:
            s: Current state observation.
            action: Action taken.
            reward: Scalar reward received.
            s_prime: Next state observation.
            is_terminal: Whether the episode ended after this transition.
        """
        self.state_prime[self.current()] = s_prime
        self.is_terminal[self.current()] = is_terminal
        super().record(s, action, reward)

    def sample(  # type: ignore[override]
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a random mini-batch of (S, A, R, S', terminal) transitions.

        Args:
            batch_size: Number of transitions to sample.

        Returns:
            Tuple of ``(states, actions, rewards, next_states, is_terminal)``
            as tensors.
        """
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
