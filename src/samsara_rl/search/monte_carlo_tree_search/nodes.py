"""MCTS tree node types.

Defines the node types that compose the Monte Carlo Tree Search tree:
decision nodes (``StateNode``), action edges (``ActionNode``), and
the shared ``TreeConfig`` that holds tree-wide settings.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import gymnasium
import torch


@dataclass
class TreeConfig:
    """Shared configuration for all nodes in an MCTS tree.

    Args:
        actions: The discrete action space available at every node.
        format_state: Optional callable that formats a state tensor
            into a human-readable string for ``StateNode.__repr__``.
            Defaults to ``str(state)``.
    """

    actions: gymnasium.spaces.Discrete
    format_state: Callable[[torch.Tensor], str] | None = field(default=None)

    def __post_init__(self) -> None:
        if self.format_state is None:
            self.format_state = lambda s: str(s)


class ActionNode:
    """An action edge in the MCTS tree.

    Represents taking a specific action from a parent ``StateNode``.
    Maintains a dictionary of observed next states, keyed by state
    hash, to track stochastic outcomes.

    Args:
        action: The integer action this node represents.
    """

    def __init__(self, action: int) -> None:
        self.action: int = action
        self.count: int = 0
        self.value: float = 0
        self.next_states: dict[str, StateNode] = {}

    def update(self, new_value: float) -> None:
        """Update the running average Q-value with a new return.

        Args:
            new_value: The discounted return from a completed simulation.
        """
        self.count += 1
        self.value = self.value + (new_value - self.value) / self.count

    def add_next_state(self, state: StateNode) -> StateNode:
        """Register a next-state outcome for this action.

        If the state has already been observed, returns the existing
        node. Otherwise stores the new node and returns it.

        Args:
            state: The ``StateNode`` reached after taking this action.

        Returns:
            The canonical ``StateNode`` for this outcome.
        """
        state_key = str(state)
        if state_key not in self.next_states:
            self.next_states[state_key] = state
        return self.next_states[state_key]


class StateNode:
    """A decision node in the MCTS tree.

    Represents a state in the search tree. Holds one ``ActionNode``
    per available action and tracks visit statistics for tree policy
    selection.

    Args:
        state: The environment state this node represents.
        config: Tree-wide settings shared by all nodes.
        terminal: Whether this node represents a terminal state.
    """

    def __init__(self, state: torch.Tensor, config: TreeConfig, terminal: bool = False) -> None:
        self.config: TreeConfig = config
        self.action_values: list[ActionNode] = [ActionNode(action) for action in range(int(config.actions.n))]
        self.state: torch.Tensor = state
        self.terminal: bool = terminal

    def __str__(self) -> str:
        """Return a byte-level key of the state tensor for dictionary keying."""
        return self.state.detach().cpu().numpy().tobytes().hex()

    def __repr__(self) -> str:
        """Return a human-readable representation using the tree's formatter."""
        fmt = self.config.format_state
        if fmt is None:
            return str(self.state)
        return fmt(self.state)

    def is_new_action(self, action: int) -> bool:
        """Check whether an action has never been tried from this node.

        Args:
            action: The action index to check.

        Returns:
            ``True`` if the action has zero visits.
        """
        return self.get_action(action).count == 0

    def _state_key(self, state: torch.Tensor) -> str:
        """Compute a hashable key for a state tensor.

        Uses raw byte representation to preserve element ordering,
        avoiding hash collisions from order-insensitive reductions.

        Args:
            state: The state tensor to hash.

        Returns:
            Hex-encoded byte string of the tensor data.
        """
        return state.detach().cpu().numpy().tobytes().hex()

    def has_seen(self, action: int, next_state: torch.Tensor) -> bool:
        """Check whether a next-state outcome has been observed for an action.

        Args:
            action: The action index.
            next_state: The resulting state tensor to look up.

        Returns:
            ``True`` if this outcome already exists in the tree.
        """
        return self._state_key(next_state) in self.get_action(action).next_states

    def get_seen_state(self, action: int, next_state: torch.Tensor) -> StateNode:
        """Retrieve an existing child node for a known action-outcome pair.

        Args:
            action: The action index.
            next_state: The resulting state tensor to look up.

        Returns:
            The existing ``StateNode`` for this outcome.
        """
        return self.get_action(action).next_states[self._state_key(next_state)]

    def get_action(self, action: int) -> ActionNode:
        """Look up an ``ActionNode`` by its integer action index.

        Args:
            action: The action index.

        Returns:
            The ``ActionNode`` at that index.
        """
        return self.action_values[action]

    def update_action(self, action: int, value: float) -> None:
        """Update the Q-value of an action with a new return.

        Args:
            action: The action index to update.
            value: The discounted return to incorporate.
        """
        self.get_action(action=action).update(value)

    def add_child(
        self,
        action: int,
        next_state: StateNode,
    ) -> StateNode:
        """Add a child state node under the given action.

        Registers the next-state with the action's ``ActionNode``.
        If the state was already observed, the existing node is kept.

        Args:
            action: The action index that produced the transition.
            next_state: The ``StateNode`` to attach as a child.

        Returns:
            The canonical ``StateNode`` for this outcome.
        """
        return self.get_action(action).add_next_state(next_state)

    def print(self, depth: int = 0) -> None:
        """Print the subtree rooted at this node for debugging.

        Args:
            depth: Current indentation depth (used in recursion).
        """
        prefix = "\t" * depth
        fmt = self.config.format_state
        state_str = fmt(self.state) if fmt is not None else str(self.state)
        print(f"{prefix}state: {state_str}")
        for action_node in self.action_values:
            for _, state_node in action_node.next_states.items():
                print(f"{prefix}\t action={action_node.action} Q={action_node.value} N={action_node.count}")
                state_node.print(depth + 2)
