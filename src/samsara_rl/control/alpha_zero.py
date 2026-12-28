from typing import Any

import torch
from torch import nn

from samsara_rl.agent import Agent
from samsara_rl.functions.neural_networks.world_model_interpreter import (
    WorldModelInterpreter,
)
from samsara_rl.search.neural_mcts.neural_mcts import NeuralMCTS
from samsara_rl.utils.math_utils import discounted_cum_trajectory, normalize
from samsara_rl.utils.memory.episode import Episode
from samsara_rl.utils.memory.episode_buffer import EpisodeBuffer
from collections.abc import Callable


class AlphaZero(Agent):
    """AlphaZero-style agent combining MCTS with a joint value-policy network.

    Uses Neural MCTS for planning and trains a shared value-policy network
    on self-play data. The value head learns to predict discounted returns
    and the policy head learns to match the MCTS visit count distribution.

    Gradients are accumulated over multiple episodes and applied
    periodically, controlled by ``gradient_update_interval``.

    Args:
        value_policy_network: Neural network whose output is
            ``[policy_logits..., value]`` — the last column is the
            scalar value estimate.
        model: Learned world model used by MCTS to simulate transitions.
        world_model_interpreter: Parses raw model output into
            next-state, reward, and terminal signal.
        mdp: Gymnasium-compatible environment.
        alpha: Learning rate passed to the base ``Agent``.
        gamma: Discount factor for computing returns.
        experiment_name: Optional name for logging.
        log_dir: Optional directory for logging output.
        post_episode_hooks: Callbacks invoked after each episode.
        post_visit_hooks: Callbacks invoked after each step.
        search_budget: Number of MCTS simulations per action selection.
        buffer_size: Capacity of the per-episode replay buffer.
        batch_size: Mini-batch size for training.
        value_loss: Loss function for the value head.
            Defaults to ``MSELoss``.
        policy_loss: Loss function for the policy head.
            Defaults to ``CrossEntropyLoss``.
        optimizer: Optimizer for the value-policy network.
            Defaults to ``Adam``.
        gradient_update_interval: Number of ``backward()`` calls
            between each ``optimizer.step()``.
    """

    def __init__(
        self,
        value_policy_network: nn.Module,
        model: nn.Module,
        world_model_interpreter: WorldModelInterpreter,
        mdp: Any,
        alpha: float = 0.01,
        gamma: float = 0.9,
        experiment_name: str | None = None,
        log_dir: str | None = None,
        post_episode_hooks: list[Any] | None = None,
        post_visit_hooks: list[Any] | None = None,
        search_budget: int = 10,
        buffer_size: int = 1000,
        batch_size: int = 64,
        value_loss: nn.Module | None = None,
        policy_loss: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        gradient_update_interval: int = 10,
        action_selector: Callable[..., int] | None = None,
    ) -> None:
        super().__init__(
            mdp,
            alpha,
            gamma,
            experiment_name,
            log_dir,
            post_episode_hooks,
            post_visit_hooks,
        )
        self.value_policy_network = value_policy_network
        self.model = model
        self.model_interpreter = world_model_interpreter
        self.search_budget = search_budget
        self.search = NeuralMCTS(
            value_policy_network,
            world_model_interpreter=world_model_interpreter,
            model=model,
        )
        self.episode_buffer = EpisodeBuffer(
            self.observation_space, mdp.action_space.n, memory_size=buffer_size
        )
        self.global_replay_buffer = EpisodeBuffer(
            self.observation_space, mdp.action_space.n, memory_size=buffer_size * 10
        )
        self.batch_size = batch_size
        self.optimizer = (
            optimizer
            if optimizer
            else torch.optim.Adam(
                lr=alpha, params=self.value_policy_network.parameters()
            )
        )
        self.policy_loss = policy_loss if policy_loss else torch.nn.CrossEntropyLoss()
        self.value_loss = value_loss if value_loss else torch.nn.MSELoss()
        self.step_count = 0
        self.gradient_update_interval = gradient_update_interval
        self.action_selector = action_selector

    def train(self) -> None:
        """Sample a batch from replay and update the value-policy network.

        Computes value and policy losses, calls ``backward()``, and
        applies ``optimizer.step()`` every ``gradient_update_interval``
        steps.
        """
        self.step_count += 1
        states, actions, value_targets = self.global_replay_buffer.sample(
            batch_size=self.batch_size
        )
        policy_prediction, value_prediction = self.value_policy_network(states)

        value_targets = normalize(action_values=value_targets, scale=2, shift=-1)
        policy_targets = actions / actions.sum(dim=1, keepdim=True)

        # input(value_targets)
        # input(value_prediction)


        # input(value_targets.shape)
        # input(value_prediction.squeeze(-1).shape)

        value_head_loss = self.value_loss(value_prediction.squeeze(-1), value_targets)
        policy_head_loss = self.policy_loss(policy_prediction, policy_targets)

        total_loss = (
            1 / self.gradient_update_interval * (value_head_loss + policy_head_loss)
        )
        total_loss.backward()

        if self.step_count % self.gradient_update_interval == 0:
            self.optimizer.step()
            self.value_policy_network.zero_grad()

    def post_episode(self, history: Episode) -> None:
        """Store discounted returns in the replay buffer and train.

        Computes per-step discounted returns from the episode rewards,
        copies them into the global replay buffer, and triggers a
        training step once sufficient data has been collected.

        Args:
            history: The completed episode.
        """
        super().post_episode(history)
        rewards = history.past_rewards()
        discounted_returns = discounted_cum_trajectory(self.gamma, rewards)
        idx = list(range(0, len(rewards)))
        self.episode_buffer.update(
            reward=discounted_returns, idx=idx, s=None, action=None
        )
        self.global_replay_buffer.copy(self.episode_buffer)
        self.episode_buffer.reset()

        if self.global_replay_buffer.curr_index > self.batch_size:
            self.train()

    def post_visit(self, history: Episode) -> None:
        """Called after each environment step. No-op for AlphaZero."""
        return super().post_visit(history)

    def select_action(self, state: Any) -> int:
        """Select an action using MCTS planning.

        Runs Neural MCTS from the current state, then samples an
        action proportionally to the visit counts (softmax over
        counts).

        Args:
            state: Current environment observation as a numpy array.

        Returns:
            The selected action index.
        """
        plan_output = self.search.plan(
            state=torch.from_numpy(state),
            actions=self.mdp.action_space,
            depth=1,
            budget=self.search_budget,
        )
        action_estimates = plan_output[1]

        # action_distribution = action_estimates.softmax(dim=0)
        if self.action_selector:
            selected_action = self.action_selector(
                action_estimates, depth=self.episode_depth
            )
        else:
            action_distribution = action_estimates / action_estimates.sum()
            # action_distribution = action_estimates.softmax(dim=0)


            selected_action = int(torch.multinomial(
                action_distribution, num_samples=1
            ).item())

        self.episode_buffer.record(
            state=state, action=action_estimates, reward=0
        )  # rewards added post episode via bellman discount
        return selected_action
