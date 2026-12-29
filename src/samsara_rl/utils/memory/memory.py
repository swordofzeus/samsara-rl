from typing import Any

import numpy as np


class Memory:
    """Base class for array-backed storage of states, actions, and rewards.

    Pre-allocates fixed-size NumPy arrays for states, actions, and
    rewards. Subclasses add recording, sampling, and indexing logic.

    Args:
        observation_space: Dimensionality of a single observation.
            When > 2, states are stored as a 2-D array of shape
            ``(memory_size, observation_space)``; otherwise as 1-D.
        action_space: Dimensionality of a single action.
            When > 2, actions are stored as a 2-D array of shape
            ``(memory_size, action_space)``; otherwise as 1-D.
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
        self.observation_space = observation_space
        self.action_space = action_space

        self.states: np.ndarray = (
            np.zeros((memory_size, observation_space), dtype=state_dtype)
            if observation_space > 2
            else np.zeros(memory_size, dtype=state_dtype)
        )
        self.actions: np.ndarray = (
            np.zeros((memory_size, action_space), dtype=action_dtype)
            if action_space > 2
            else np.zeros(memory_size, dtype=action_dtype)
        )
        self.rewards: np.ndarray = np.zeros(memory_size, dtype=reward_dtype)
        self.memory_size = memory_size
        self.curr_index = 0

    def current_state(self) -> Any:
        """Return the most recently written state."""
        return self.past_states()[-1]

    def past_states(self) -> np.ndarray:
        """Return all states from index 0 through ``curr_index`` inclusive."""
        return self.states[0 : self.curr_index + 1]

    def past_actions(self) -> np.ndarray:
        """Return all actions from index 0 through ``curr_index`` inclusive."""
        return self.actions[0 : self.curr_index + 1]

    def past_rewards(self) -> np.ndarray:
        """Return all rewards from index 0 through ``curr_index`` inclusive."""
        return self.rewards[0 : self.curr_index + 1]
