from samsara_rl.search.monte_carlo_tree_search.monte_carlo_tree_search import (
    MonteCarloSearch,
    MonteCarloTreeSearch,
    Transition,
)
from collections.abc import Callable
from typing import Any
import torch
from torch import nn
from samsara_rl.functions.neural_networks.world_model_interpreter import (
    WorldModelInterpreter,
)
from samsara_rl.search.monte_carlo_search import MonteCarloSearch
from samsara_rl.search.monte_carlo_tree_search.nodes import (
    StateNode,
    TreeConfig,
)
import gymnasium
import math
from samsara_rl.search.policy.puct import PUCT


class NeuralMCTS(MonteCarloTreeSearch):
    def __init__(
        self,
        policy_value_network: nn.Module,
        model: Any,
        world_model_interpreter: WorldModelInterpreter,
        tree_policy: Callable[[StateNode], int] | None = None,
        explore_bonus: float = 1,
    ) -> None:
        tree_policy = (
            PUCT(explore_bonus=explore_bonus, policy_value_network=policy_value_network)
            if not tree_policy
            else tree_policy
        )
        self.policy_value_network = policy_value_network
        super().__init__(None, model, world_model_interpreter, tree_policy)  # type: ignore[arg-type]

    @torch.no_grad()
    def rollout(
        self,
        trajectory: list[Transition],
        actions: gymnasium.spaces.Discrete,
        depth: int,
        gamma: float,
    ) -> None:
        current_state = trajectory[-1].state_node
        reward_estiamte = 0.0
        model_output_dtype = next(self.policy_value_network.parameters()).dtype
        if not current_state.terminal:
            curr_state_tensor = current_state.state.to(model_output_dtype).unsqueeze(0)
            _policy_out, value_out = self.policy_value_network(curr_state_tensor)
            reward_estiamte = value_out.squeeze().item()

        trajectory[-1].reward = reward_estiamte
