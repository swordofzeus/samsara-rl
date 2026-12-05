import torch
import torch.nn.functional as F

from samsara_rl.search.monte_carlo_tree_search.monte_carlo_tree_search import (
    MonteCarloTreeSearch,
)


def test_monte_carlo_search(
    grid_world_mdp_one_hot,
    grid_world_model_interpretor,
    grid_world_stochastic_policy,
    grid_world_trained_model,
):
    model_dtype = next(grid_world_trained_model.parameters()).dtype
    start_state = F.one_hot(torch.tensor(2), num_classes=16).to(dtype=model_dtype)
    mc_search = MonteCarloTreeSearch(
        grid_world_stochastic_policy,
        grid_world_trained_model,
        grid_world_model_interpretor,
    )

    expected_rewards = mc_search.plan(
        state=start_state,
        depth=8,
        budget=20,
        actions=grid_world_mdp_one_hot.action_space,
        gamma=0.99,
        format_state=lambda s: str(torch.argmax(s).item()),
    )
    best_action = torch.argmax(expected_rewards).item()
    assert best_action == 2
