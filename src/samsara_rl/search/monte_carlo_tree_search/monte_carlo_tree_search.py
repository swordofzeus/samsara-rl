from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import gymnasium
import torch
import torch.nn.functional as F

from samsara_rl.functions.neural_networks.world_model_interpreter import (
    WorldModelInterpreter,
)
from samsara_rl.search.monte_carlo_search import MonteCarloSearch
from samsara_rl.search.monte_carlo_tree_search.nodes import (
    StateNode,
    TreeConfig,
)
from samsara_rl.search.policy.ucb import UCB
from samsara_rl.search.search import Search


@dataclass
class Transition:
    """A single step recorded during tree traversal.

    Captures which state was visited, what action was chosen,
    the reward observed, and whether the outcome was terminal.
    Fields may be ``None`` for untried actions (before expansion)
    or for the final child entry appended by ``expand``.

    Args:
        state_node: The ``StateNode`` where this step originates.
        action: The integer action taken, or ``None`` for the
            terminal child entry appended by expansion.
        reward: The immediate reward received, or ``None`` when
            the reward has not yet been filled (before rollout).
        terminal: Whether the transition led to a terminal state,
            or ``None`` for untried actions.
    """

    state_node: StateNode
    action: int | None
    reward: float | None
    terminal: bool | None


class MonteCarloTreeSearch(Search):
    """Monte Carlo Tree Search for stochastic environments.

    A variation of MCTS designed for environments where the same
    action can produce different next states. Each action edge
    (``ActionNode``) maintains a dictionary of observed outcomes
    keyed by state hash, so when the world model produces a new
    next state the tree branches into a separate ``StateNode``
    child rather than collapsing into an existing one.

    The search tree is built incrementally over a fixed budget of
    simulations. Each simulation consists of four phases:

    1. **Selection** — walk down the tree using the tree policy
       (default UCB) until reaching an untried action or an unseen
       next-state outcome.
    2. **Expansion** — query the world model for the transition and
       attach a new child ``StateNode`` to the tree.
    3. **Rollout** — estimate the new node's value via a random
       simulation delegated to ``MonteCarloSearch``.
    4. **Backpropagation** — propagate the discounted return back
       up the traversed path, updating each action's Q-value.

    Args:
        policy: Rollout policy mapping state tensors to actions.
        model: Learned world model predicting (next_state, reward,
            terminal) from (state, action).
        world_model_interpreter: Parses raw model output into
            next-state, reward, and terminal signal.
        tree_policy: Callable that selects an action given a
            ``StateNode``. Defaults to ``UCB``.
    """

    def __init__(
        self,
        policy: Callable[..., torch.Tensor],
        model: Any,
        world_model_interpreter: WorldModelInterpreter,
        tree_policy: Callable[[StateNode], int] | None = None,
    ) -> None:
        super().__init__(policy, model, world_model_interpreter)
        self.tree_policy = tree_policy if tree_policy else UCB()
        self.mc_search = MonteCarloSearch(
            self.policy, self.model, self.world_model_interpreter
        )

    def sample_environment(
        self, state_node: StateNode, action: int
    ) -> tuple[float, torch.Tensor, bool]:
        """Query the world model for a single (state, action) transition.

        Args:
            state_node: The current state node.
            action: The integer action to simulate.

        Returns:
            A tuple of (reward, next_state, terminal).
        """
        action_encoded = F.one_hot(
            torch.tensor(action, device=state_node.state.device),
            num_classes=len(state_node.action_values),
        ).to(dtype=state_node.state.dtype)
        state_action_encoded = torch.hstack((state_node.state, action_encoded))
        output = self.model(state_action_encoded.unsqueeze(0))
        _, reward, terminal_logits = self.world_model_interpreter.parse(output)
        next_state = self.world_model_interpreter.predicted_next_state(output).squeeze(
            0
        )
        terminal = bool(
            self.world_model_interpreter.is_terminal(terminal_logits).any().item()
        )

        return float(reward.squeeze().item()), next_state, terminal

    def selection(
        self, state_node: StateNode, trajectory: list[Transition] | None = None
    ) -> tuple[list[Transition], StateNode | None]:
        """Walk down the tree using the tree policy until a leaf or new action.

        Recursively selects actions via the tree policy until it finds
        an untried action or an unseen next-state outcome.

        Args:
            state_node: The node to start selection from.
            trajectory: Accumulated transitions from prior recursion.

        Returns:
            A tuple of (trajectory, selected_state) where selected_state
            is the new ``StateNode`` to expand, or ``None`` if the action
            is untried.
        """
        trajectory = trajectory if trajectory else []
        selected_state = None

        if state_node.terminal:
            return trajectory, selected_state

        next_action = self.tree_policy(state_node)

        if state_node.is_new_action(next_action):
            trajectory.append(
                Transition(state_node, action=next_action, reward=None, terminal=None)
            )
            return trajectory, selected_state
        with torch.no_grad():
            reward, next_state, terminal = self.sample_environment(
                state_node, action=next_action
            )

        trajectory.append(
            Transition(
                state_node=state_node,
                action=next_action,
                reward=reward,
                terminal=terminal,
            )
        )

        if not state_node.has_seen(next_action, next_state) or terminal:
            selected_state = StateNode(
                next_state, config=state_node.config, terminal=terminal
            )
            return trajectory, selected_state

        selected_state = state_node.get_seen_state(next_action, next_state)
        return self.selection(
            selected_state, trajectory=trajectory
        )  # already visited state, recurse

    def expand(
        self, trajectory: list[Transition], selected_state: StateNode | None
    ) -> list[Transition]:
        """Expand the tree by adding a new child node.

        If selection returned an untried action (``selected_state`` is
        ``None``), queries the world model to obtain the next state.
        Attaches the child to the tree and appends a final entry to
        the trajectory for use by rollout.

        Args:
            trajectory: The trajectory built during selection.
            selected_state: The new ``StateNode`` to attach, or ``None``
                if the action was untried.

        Returns:
            The extended trajectory with the new child entry appended.
        """
        curr_state_node = trajectory[-1].state_node
        selected_action = trajectory[-1].action

        if curr_state_node.terminal:
            trajectory[-1].reward = 0
            return trajectory

        selected_action = cast(int, selected_action)
        if selected_state is None:
            with torch.no_grad():
                reward, next_state, terminal = self.sample_environment(
                    curr_state_node, selected_action
                )
            trajectory[-1].reward = reward
            selected_state = StateNode(
                next_state, config=curr_state_node.config, terminal=terminal
            )

        next_state_node = curr_state_node.add_child(
            action=selected_action,
            next_state=selected_state,
        )

        trajectory.append(
            Transition(
                state_node=next_state_node,
                action=None,
                reward=0 if next_state_node.terminal else None,
                terminal=next_state_node.terminal,
            )
        )

        return trajectory

    def backpropagate(self, gamma: float, trajectory: list[Transition]) -> None:
        """Propagate the simulated return back up the trajectory.

        Walks the trajectory in reverse, computing the cumulative
        discounted return and updating each visited action's Q-value.

        Args:
            gamma: Discount factor.
            trajectory: The full trajectory from selection + expansion.
        """
        cum_reward: float = 0.0
        for step in trajectory[::-1]:
            cum_reward = cast(float, step.reward) + gamma * cum_reward
            state = step.state_node
            if step.action is not None:
                state.update_action(step.action, cum_reward)

    def rollout(
        self,
        trajectory: list[Transition],
        actions: gymnasium.spaces.Discrete,
        depth: int,
        gamma: float,
    ) -> None:
        """Estimate the value of the newly expanded node via simulation.

        Delegates to ``MonteCarloSearch`` for a single random rollout
        from the last node in the trajectory. Skips simulation if the
        node is terminal.

        Args:
            trajectory: The trajectory ending at the expanded node.
            actions: The discrete action space.
            depth: Maximum rollout depth.
            gamma: Discount factor.
        """
        reward = trajectory[-1].reward
        current_state = trajectory[-1].state_node
        if not current_state.terminal:
            child_action = self.policy(current_state.state.unsqueeze(0))
            rollout = self.mc_search.plan(
                trajectory[-1].state_node.state,
                actions,
                depth,
                1,
                gamma,
                evaluate_actions=child_action,
            )
            reward = torch.max(rollout).item()

        trajectory[-1].reward = reward

    def _plan(self, root: StateNode, depth: int, gamma: float) -> None:
        """Run one full simulation: select, expand, rollout, backpropagate.

        Args:
            root: The root node of the search tree.
            depth: Maximum rollout depth.
            gamma: Discount factor.
        """
        trajectory, selected_state = self.selection(root)
        expanded_trajectory = self.expand(trajectory, selected_state)
        self.rollout(
            expanded_trajectory, actions=root.config.actions, depth=depth, gamma=gamma
        )
        self.backpropagate(gamma, trajectory)

    def plan(
        self,
        state: torch.Tensor,
        actions: gymnasium.spaces.Discrete,
        depth: int,
        budget: int,
        gamma: float = 1,
        format_state: Callable[[torch.Tensor], str] | None = None,
    ) -> torch.Tensor:
        """Build a search tree and return estimated action values.

        Runs ``budget`` simulations from the given state, then
        returns the mean Q-value for each action at the root.

        Args:
            state: The current state to plan from.
            actions: The discrete action space to search over.
            depth: Maximum rollout depth per simulation.
            budget: Number of simulations to run.
            gamma: Discount factor for future rewards.
            format_state: Optional formatter for human-readable
                state display during debugging.

        Returns:
            Tensor of estimated Q-values, one per action.
        """
        self._validate_params(depth, budget, gamma)
        config = TreeConfig(actions=actions, format_state=format_state)
        root = StateNode(state, config=config)
        for _ in range(budget):
            self._plan(root, depth, gamma)
        action_estimates = torch.tensor([action.value for action in root.action_values])
        return action_estimates
