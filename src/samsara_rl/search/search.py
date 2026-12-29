from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import gymnasium
import torch

from samsara_rl.functions.neural_networks.world_model_interpreter import (
    WorldModelInterpreter,
)


class Search(ABC):
    """Base class for forward search planning algorithms.

    Uses a learned world model and a rollout policy to simulate
    trajectories from a given state, evaluating candidate actions.

    Subclasses implement the specific search strategy (e.g. Monte Carlo
    rollouts, tree search) in the ``plan`` method. Each implementation
    returns a 1D tensor of action preferences where higher values
    indicate stronger actions — the exact interpretation depends on
    the implementation (e.g. mean discounted returns, visit counts).

    Args:
        policy: Callable mapping state -> action, used during rollouts
            to select actions beyond the initial candidate.
        model: Environment model (e.g. a learned neural network) that
            predicts (next_state, reward, terminal) given (state, action).
        world_model_interpreter: Interpreter that parses the raw model
            output into next-state logits, reward, and terminal signal.
    """

    def __init__(
        self,
        policy: Callable[..., torch.Tensor],
        model: Any,
        world_model_interpreter: WorldModelInterpreter,
    ) -> None:
        self.policy = policy
        self.model = model
        self.world_model_interpreter = world_model_interpreter

    def _validate_params(self, depth: int, budget: int, gamma: float) -> None:
        """Validate planning parameters.

        Raises:
            ValueError: If gamma is not in (0, 1], or depth/budget are not positive.
        """
        if gamma <= 0 or gamma > 1:
            raise ValueError("Gamma must be between 0-1")
        if depth < 1:
            raise ValueError("Depth must be at least 1")
        if budget < 1:
            raise ValueError("Budget must be at least 1")

    @abstractmethod
    def plan(
        self,
        state: torch.Tensor,
        actions: gymnasium.spaces.Discrete,
        depth: int,
        budget: int,
        gamma: float = 1,
    ) -> torch.Tensor:
        """Search forward from state and return action preferences.

        Returns a 1D tensor with one scalar per action where higher
        values indicate stronger actions. The exact interpretation
        depends on the implementation (e.g. mean discounted returns
        for Monte Carlo Search, visit counts for MCTS).

        Args:
            state: The current state to plan from.
            actions: The discrete action space to search over.
            depth: Maximum simulation depth per rollout.
            budget: Number of rollouts or simulations to run per action.
            gamma: Discount factor for future rewards (0 < gamma <= 1).

        Returns:
            Tensor of action preferences, one per action.
        """
        ...
