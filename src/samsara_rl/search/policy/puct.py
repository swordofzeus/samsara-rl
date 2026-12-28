import torch
from torch import nn

from samsara_rl.search.monte_carlo_tree_search.nodes import StateNode
from samsara_rl.utils.math_utils import normalize


class PUCT:
    """Predictor + UCB tree policy for Neural MCTS.

    Selects the action that maximises:

        Q_norm(a) + c * π(a|s) * sqrt(N) / (1 + n(a))

    where π(a|s) is the policy prior from the value-policy network
    and Q-values are normalised to [-1, 1] via min-max scaling.

    Args:
        explore_bonus: Exploration constant *c*.
        policy_value_network: Network whose output is
            ``[policy_logits..., value]``.
    """

    def __init__(self, explore_bonus: float, policy_value_network: nn.Module) -> None:
        self.explore_bonus = explore_bonus
        self.policy_value_network = policy_value_network

    @torch.no_grad()
    def __call__(self, s: StateNode) -> int:
        """Select an action from the given state node using PUCT.

        Args:
            s: The ``StateNode`` to select an action from.

        Returns:
            The integer action index with the highest PUCT score.
        """
        action_counts = torch.tensor(
            [x.count for x in s.action_values], requires_grad=False
        )
        action_values = torch.tensor(
            [x.value for x in s.action_values], requires_grad=False
        )
        total_state_visit = torch.sum(action_counts)
        action_values = normalize(action_values, scale=2, shift=-1)
        model_output_dtype = next(self.policy_value_network.parameters()).dtype
        state_tensor = s.state.to(model_output_dtype).unsqueeze(0)
        policy_logits, _value_logits = self.policy_value_network(state_tensor)
        policy_distribution = torch.softmax(policy_logits, dim=-1).squeeze(0)

        puct_values = (
            action_values
            + self.explore_bonus
            * policy_distribution
            * torch.sqrt(total_state_visit)
            / (1 + action_counts)
        )
        return int(torch.argmax(puct_values).item())
