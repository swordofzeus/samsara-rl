import numpy as np
import torch

from samsara_rl.control.alpha_zero import AlphaZero


def test_alpha_zero_convergence_grid_world(
    grid_world_mdp_one_hot, grid_world_model_interpretor, grid_world_trained_model, grid_world_value_policy_network
):
    """AlphaZero should learn to navigate toward the goal on a 4x4 GridWorld.

    After training, states adjacent to the terminal state (15) should
    show a clear preferred action pointing toward the goal.
    """
    import logging

    logging.basicConfig(level=logging.DEBUG)
    az = AlphaZero(
        mdp=grid_world_mdp_one_hot,
        model=grid_world_trained_model,
        world_model_interpreter=grid_world_model_interpretor,
        gamma=0.99,
        value_policy_network=grid_world_value_policy_network,
        alpha=0.007,
        gradient_update_interval=4,
        search_budget=60,
    )

    az.evaluate(max_iter=100)

    state_arr = [torch.nn.functional.one_hot(torch.tensor(s), num_classes=16).to(torch.float64) for s in range(16)]
    visit_counts = torch.vstack([
        az.search.plan(
            state=state,
            actions=grid_world_mdp_one_hot.action_space,
            depth=1,
            budget=40,
            gamma=0.99
        )
        for state in state_arr
    ])

    policy = visit_counts.argmax(dim=1).view(4, 4)
    assert np.array_equal(policy[2, 2:], np.array([3, 1])) or np.array_equal(policy[2:, 2], np.array([1, 3]))
