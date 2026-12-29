from typing import Any

import numpy as np
import torch

from samsara_rl.utils.memory.memory import Memory


class EpisodeBuffer(Memory):
    """Circular buffer for storing episode data (states, actions, rewards).

    Wraps around when ``memory_size`` is exceeded, overwriting the
    oldest entries. Supports batch copying from another buffer and
    uniform random sampling for training.

    Args:
        observation_space: Dimensionality of a single observation.
        action_space: Dimensionality of a single action.
        memory_size: Maximum number of entries the buffer can hold.
        state_dtype: NumPy dtype for the states array.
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
        self.random_generator = np.random.default_rng()

    def copy(self, buffer: "EpisodeBuffer") -> None:
        """Copy all recorded entries from *buffer* into this buffer.

        Entries are written starting at the current write position and
        wrap around using modular indexing.

        Args:
            buffer: Source buffer whose first ``curr_index`` entries
                are copied.

        Raises:
            ValueError: If the source buffer's capacity exceeds this
                buffer's capacity.
        """
        if buffer.memory_size > self.memory_size:
            raise ValueError(
                f"Cannot copy buffer of size {buffer.memory_size} into buffer with smaller size {self.memory_size}"
            )

        count = min(buffer.curr_index, buffer.memory_size)

        src_idx = (buffer.curr_index - count + np.arange(count)) % buffer.memory_size

        dst_idx = (self.current() + np.arange(count)) % self.memory_size

        self.states[dst_idx] = buffer.states[src_idx]
        self.actions[dst_idx] = buffer.actions[src_idx]
        self.rewards[dst_idx] = buffer.rewards[src_idx]

        self.curr_index += count

    def reset(self) -> None:
        """Zero out all arrays and reset the write index."""
        self.curr_index = 0
        self.states.fill(0)
        self.actions.fill(0)
        self.rewards.fill(0)

    def current(self) -> int:
        """Return the current write position (mod ``memory_size``)."""
        return self.curr_index % self.memory_size

    def previous(self) -> int:
        """Return the position before the current write position."""
        return self.curr_index % self.memory_size - 1

    def update(self, s: Any, action: Any, reward: Any, idx: list[int]) -> None:
        """Overwrite specific indices for states, actions, or rewards.

        Only non-``None`` arguments are written.

        Args:
            s: States to write, or ``None`` to skip.
            action: Actions to write, or ``None`` to skip.
            reward: Rewards to write, or ``None`` to skip.
            idx: List of buffer indices to overwrite.
        """
        if s is not None:
            self.states[idx] = s
        if reward is not None:
            self.rewards[idx] = reward
        if action is not None:
            self.actions[idx] = action

    def record(self, state: Any, action: Any, reward: float) -> None:
        """Append a single (state, action, reward) entry and advance the write index.

        Args:
            state: Observation to store.
            action: Action to store.
            reward: Scalar reward to store.
        """
        self.states[self.current()] = state
        self.rewards[self.current()] = reward
        self.actions[self.current()] = action
        self.curr_index += 1

    def next(self, index: int) -> int:
        """Return *index* wrapped to buffer capacity.

        Args:
            index: Raw index to wrap.

        Returns:
            ``index % memory_size``.
        """
        return index % self.memory_size

    def sample(self, batch_size: int, idx: Any = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a random mini-batch of (states, actions, rewards).

        Args:
            batch_size: Number of entries to sample.
            idx: If provided, use these indices instead of random
                sampling.

        Returns:
            Tuple of ``(states, actions, rewards)`` as tensors.
        """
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
