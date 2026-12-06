import torch
import torch.nn.functional as F

from samsara_rl.search.monte_carlo_tree_search.monte_carlo_tree_search import (
    MonteCarloTreeSearch,
)
from samsara_rl.search.monte_carlo_tree_search.nodes import StateNode, TreeConfig


def test_monte_carlo_tree_search(
    grid_world_mdp_one_hot,
    grid_world_model_interpretor,
    grid_world_stochastic_policy,
    grid_world_trained_model,
):
    model_dtype = next(grid_world_trained_model.parameters()).dtype
    start_state = F.one_hot(torch.tensor(2), num_classes=16).to(dtype=model_dtype)
    mcts = MonteCarloTreeSearch(
        grid_world_stochastic_policy,
        grid_world_trained_model,
        grid_world_model_interpretor,
    )

    budget = 50
    config = TreeConfig(
        actions=grid_world_mdp_one_hot.action_space,
        format_state=lambda s: str(torch.argmax(s).item()),
    )
    root = StateNode(start_state, config=config)
    for _ in range(budget):
        mcts._plan(root, depth=8, gamma=0.99)

    action_counts = [action.count for action in root.action_values]
    best_action = max(range(len(action_counts)), key=lambda i: action_counts[i])
    assert best_action == 2
