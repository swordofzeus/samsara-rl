import math

import torch

from samsara_rl.search.monte_carlo_tree_search import StateNode
from samsara_rl.utils.math_utils import normalize


class UCB:
    """Upper Confidence Bound tree policy for MCTS.

    Selects the action that maximises the UCB1 formula:

        Q_norm(a) + c * sqrt(ln(N) / n(a))

    where Q-values are normalised to [0, 1] per-node so the
    exploration bonus remains meaningful regardless of reward scale.
    Untried actions (n=0) receive infinite UCB and are always
    selected first.

    Args:
        explore_bonus: Exploration constant *c*. Defaults to sqrt(2).
    """

    def __init__(self, explore_bonus: float = math.sqrt(2)) -> None:
        self.explore_bonus = explore_bonus

    def __call__(self, s: StateNode) -> int:
        """Select an action from the given state node using UCB1.

        Args:
            s: The ``StateNode`` to select an action from.

        Returns:
            The integer action index with the highest UCB score.
        """
        action_counts = torch.tensor([x.count for x in s.action_values], requires_grad=False)
        action_values = torch.tensor([x.value for x in s.action_values], requires_grad=False)
        total_state_visit = torch.sum(action_counts)
        total_state_visit_tensor = torch.full((action_values.shape[0],), torch.log(total_state_visit).item())
        action_values = normalize(action_values)
        ucb = torch.where(
            action_counts == 0,
            torch.tensor(math.inf),
            action_values + self.explore_bonus * torch.sqrt(torch.divide(total_state_visit_tensor, action_counts)),
        )
        return int(torch.argmax(ucb).item())
