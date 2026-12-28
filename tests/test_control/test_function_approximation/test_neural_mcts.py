import torch
import torch.nn.functional as F

from samsara_rl.search.neural_mcts.neural_mcts import NeuralMCTS
from samsara_rl.functions.neural_networks.world_model_interpreter import (
    WorldModelInterpreter,
)
from samsara_rl.search.monte_carlo_tree_search.nodes import StateNode, TreeConfig
from samsara_rl.functions.neural_networks.fully_connected import FullyConnected
import math
import pytest


def test_neural_monte_carlo_tree_search(
    grid_world_mdp_one_hot,
    grid_world_model_interpretor,
    grid_world_trained_model,
    grid_world_value_policy_network
):
    model_dtype = next(grid_world_trained_model.parameters()).dtype
    start_state = F.one_hot(torch.tensor(2), num_classes=16).to(dtype=model_dtype)

    neural_mcts = NeuralMCTS(
        policy_value_network=grid_world_value_policy_network,
        model=grid_world_trained_model,
        world_model_interpreter=grid_world_model_interpretor,
        explore_bonus=1,
    )
    mcts_visit_counts = neural_mcts.plan(
        state=start_state,
        actions=grid_world_mdp_one_hot.action_space,
        depth=2,
        budget=50,
    )[1]

    assert mcts_visit_counts.argmax().item() == 2
