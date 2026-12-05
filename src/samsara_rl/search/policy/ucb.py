from samsara_rl.search.monte_carlo_tree_search import StateNode
import math
import torch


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

    def normalize(self, action_values: torch.Tensor) -> torch.Tensor:
        """Normalise Q-values to [0, 1] using min-max scaling.

        Returns the values unchanged when all values are equal
        (avoiding division by zero).

        Args:
            action_values: Raw Q-values for each action.

        Returns:
            Normalised Q-values in [0, 1].
        """
        q_min = torch.min(action_values)
        q_max = torch.max(action_values)
        if not torch.equal(q_min, q_max):
            return (action_values - q_min) / (q_max - q_min)
        return action_values

    def __call__(self, s: StateNode) -> int:
        """Select an action from the given state node using UCB1.

        Args:
            s: The ``StateNode`` to select an action from.

        Returns:
            The integer action index with the highest UCB score.
        """
        action_counts = torch.tensor(
            [x.count for x in s.action_values], requires_grad=False
        )
        action_values = torch.tensor(
            [x.value for x in s.action_values], requires_grad=False
        )
        total_state_visit = torch.sum(action_counts)
        total_state_visit_tensor = torch.full(
            (action_values.shape[0],), torch.log(total_state_visit)
        )
        action_values = self.normalize(action_values=action_values)
        ucb = torch.where(
            action_counts == 0,
            torch.tensor(math.inf),
            action_values
            + self.explore_bonus
            * torch.sqrt(torch.divide(total_state_visit_tensor, action_counts)),
        )
        return torch.argmax(ucb).item()
