# Samsara RL

<p align="center">
  <img src="img/samsara-rl.png" alt="Samsara RL" width="200">
</p>

[![CI](https://github.com/swordofzeus/samsara-rl/actions/workflows/main.yml/badge.svg)](https://github.com/swordofzeus/samsara-rl/actions/workflows/main.yml)

A vectorized NumPy implementation of foundational reinforcement learning algorithms, following David Silver's RL lecture series, Sutton and Barto book and other papers cited when referenced. Built for clarity, learning as well as speed.

Applications of RL include robotic manipulation, LLM fine-tuning, financial portfolio management, and control systems.

---

## Algorithms

| Algorithm | Category | How It Works | Good For | Limitations |
|-----------|----------|-------------|----------|-------------|
| [Policy Iteration](#policy-iteration) | Planning | Alternates policy evaluation (Bellman expectation) and greedy improvement until convergence | Small MDPs with known dynamics | Requires full model (transition + reward matrices) |
| [Value Iteration](#value-iteration) | Planning | Applies Bellman optimality equation directly; extracts policy at convergence | Small MDPs with known dynamics | Requires full model; slower per-iteration than policy iteration for large state spaces |
| [Monte Carlo](#monte-carlo) | Tabular Prediction | Estimates Q(s, a) from sampled episode returns using constant-alpha updates | Episodic tasks; unbiased value estimates | High variance; must wait until episode end |
| [TD(λ)](#tdλ) | Tabular Prediction | One-step bootstrapping with eligibility traces for online Q updates | Online learning; continuous tasks | Biased estimates from bootstrapping |
| [SARSA](#sarsa) | Tabular Control | On-policy TD control; bootstraps from action actually taken under ε-greedy | Safe exploration; risk-sensitive tasks | Learns ε-greedy value, not optimal value |
| [Q-Learning](#q-learning) | Tabular Control | Off-policy TD control; bootstraps from max Q(S', a) regardless of action taken | Learning optimal policy while exploring | Maximization bias; can overestimate Q values |
| [Linear Semi-Gradient TD(λ)](#semi-gradient-tdλ-control) | Value Approximation | TD(λ) with linear function approximation and eligibility traces | Large/continuous state spaces with known features | Linear capacity; requires manual feature engineering |
| [DQN](#deep-q-network) | Value Approximation | Neural network Q-function with replay buffer and target network | High-dimensional continuous state spaces | Maximization bias; training instability |
| [Double DQN](#deep-q-network) | Value Approximation | DQN with decoupled action selection and evaluation to reduce overestimation | Same as DQN with more stable Q estimates | Still sensitive to hyperparameters |
| [Monte Carlo Policy Gradient](#monte-carlo-policy-gradient) | Policy Gradient | Accumulates policy gradients over a batch of episodes using discounted returns, then updates the policy network | Episodic tasks; continuous or large state spaces | High variance; must wait until episode end; sensitive to baseline choice |
| [REINFORCE](#reinforce) | Policy Gradient | Special case of MC Policy Gradient with episodes_per_update=1; updates after every episode | Simple episodic tasks; learning/prototyping | Highest variance; no gradient averaging across episodes |
| [TD Actor-Critic](#actor-critic) | Actor Critic | Separate actor (policy) and critic (value) networks; critic provides TD-based advantage signal to guide policy updates | Continuous state spaces; lower variance than REINFORCE | Sensitive to learning rate ratio between actor and critic; value function can have stale estimates for unvisited states |
| [Deep Dyna-Q](#deep-dyna-q) | Dyna (Model-Based + Model-Free) | Learns a world model from real transitions, then generates simulated experience to accelerate Q-network training via Dyna-style planning | Sample-efficient learning; environments where real interactions are expensive | World model errors compound during planning; sensitive to model accuracy |
| [World Model Trainer](#world-model-trainer) | Model Learning | Collects experience via a given policy and trains a world model to predict next states, rewards, and terminal signals from (state, action) pairs | Pre-training a world model before using it in planning agents (e.g. Deep Dyna-Q, Monte Carlo Search) | Does not learn a policy itself; world model quality depends on coverage of the exploration policy |
| [Monte Carlo Search](#monte-carlo-search) | Forward Search | Vectorized forward search that evaluates each action by averaging discounted returns from multiple stochastic rollouts through a learned world model, running all rollouts in parallel via batched tensor operations | Action selection in model-based RL; not a standalone algorithm but a planning subroutine that can be used by model-based agents | Accuracy depends on world model quality; computationally expensive with large action spaces or deep rollouts |
| [Monte Carlo Tree Search](#monte-carlo-tree-search) | Forward Search | Builds a search tree incrementally via selection, expansion, rollout, and backpropagation; supports both deterministic and stochastic environments by branching action edges into multiple child states when the world model produces different outcomes | Deeper look-ahead than flat Monte Carlo rollouts; composable tree policy (default UCB, swappable via callable interface) | Tree growth is memory-intensive; rollout quality depends on world model accuracy; computational cost scales with budget and depth |
| [Neural Monte Carlo Tree Search](#neural-monte-carlo-tree-search) | Forward Search | Replaces random rollouts with a value network and swaps UCB for PUCT — a policy-weighted exploration bonus from a joint value-policy network. The value head estimates leaf node values; the policy head biases tree exploration toward promising actions | Deeper, more efficient search than random rollouts; backbone of AlphaZero-style agents | Requires a trained value-policy network; search quality bounded by network accuracy |
| [AlphaZero](#alphazero) | Model-Based Control | Adaptation of [AlphaZero](https://arxiv.org/abs/1712.01815) (Silver et al., 2017) to single-player MDPs using a learned world model. Combines Neural MCTS with a joint value-policy network — the policy head learns to match MCTS visit count distributions; the value head learns to predict discounted returns from real environment rewards | Learning from scratch with no domain heuristics; self-improving loop where better networks produce better searches which produce better training data | Computationally expensive (full MCTS at every action); slow early learning while network outputs are random noise |
| Parallel AlphaZero | Model-Based Control | Distributed AlphaZero where MCTS search runs in parallel across workers; supports two-player zero-sum games instead of single-player MDP | Next Release | Next Release |

---

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Planning](#planning)
   - [MDP Structure](#mdp-structure)
   - [Policy Iteration](#policy-iteration)
   - [Value Iteration](#value-iteration)
4. [Model-Free Prediction](#model-free-prediction)
   - [Monte Carlo](#monte-carlo)
   - [TD Learning](#td-learning)
5. [Model-Free Control](#model-free-control)
   - [SARSA](#sarsa)
   - [Q-Learning](#q-learning)
6. [Function Approximation](#function-approximation)
   - [Linear Function Approximation](#linear-function-approximation)
   - [Semi-Gradient TD(λ) Control](#semi-gradient-tdλ-control)
   - [SARSA (Function Approximation)](#sarsa-function-approximation)
   - [Q-Learning (Function Approximation)](#q-learning-function-approximation)
7. [Deep Q-Network](#deep-q-network)
8. [Policy Gradient](#policy-gradient)
    - [Monte Carlo Policy Gradient](#monte-carlo-policy-gradient)
    - [REINFORCE](#reinforce)
9. [Actor-Critic](#actor-critic)
10. [Deep Dyna-Q](#deep-dyna-q)
11. [World Model Trainer](#world-model-trainer)
12. [Monte Carlo Search](#monte-carlo-search)
13. [Monte Carlo Tree Search](#monte-carlo-tree-search)
14. [Neural Monte Carlo Tree Search](#neural-monte-carlo-tree-search)
15. [AlphaZero](#alphazero)

---

## Installation

```bash
pip install samsara-rl
```

---

## Quick Start

```python
from samsara_rl.mdp.grid_world.grid_world_mdp import GridWorldMDP
from samsara_rl.planning.policy_iteration import PolicyIteration

mdp = GridWorldMDP()
pi = PolicyIteration(mdp)
policy = pi.find_optimal_policy()
```

---

## Observation Preprocessing

Samsara agents expect observations to be passed directly to the network — there is no built-in preprocessing layer. The environment's output must match the network's expected input shape and dtype.

If the environment's raw observations don't match what the network needs, wrap the environment using Gymnasium's `ObservationWrapper` to transform observations at the boundary. This follows the [CleanRL](https://github.com/vwxyzjn/cleanrl) convention: preprocessing lives in the environment wrapper, not inside the agent or network.

For example, GridWorld emits integer state indices, but a neural network expects float vectors. A one-hot wrapper converts at the boundary:

```python
import gymnasium as gym
import numpy as np
from gymnasium import spaces

class OneHotWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        n = env.observation_space.n
        self.n = n
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(n,), dtype=np.float32)

    def observation(self, obs):
        one_hot = np.zeros(self.n, dtype=np.float32)
        one_hot[obs] = 1.0
        return one_hot

env = OneHotWrapper(GridWorldMDP())
```

**Dtype alignment:** PyTorch networks default to `float32`, but NumPy defaults to `float64`. The replay buffer and episode storage infer their dtype from the network, so observations are automatically cast on storage. If you define a network with `dtype=torch.float64`, everything will align to `float64`. For custom networks, ensure the network's parameter dtype matches the observations flowing in — or use `FullyConnected(input_dim, hidden_dim, output_dim, dtype=torch.float32)` to set it explicitly.

---

## Planning

Planning algorithms assume full knowledge of environment dynamics (transition probabilities and reward function). While not "true RL" — agents never have access to dynamics in practice — planning provides the theoretical foundation all RL algorithms build on.

### MDP Structure

MDPs are represented as NumPy arrays. The included `GridWorldMDP` implements the 4x4 grid world from David Silver's Lecture 3.

| Attribute                        | Shape        | Description                                      |
|----------------------------------|--------------|--------------------------------------------------|
| `state_action_transition_matrix` | `(S, A, S')` | T(s, a, s') — transition probabilities           |
| `reward_matrix`                  | `(S, A, S')` | R(s, a, s') — reward for each transition         |

### Policy Iteration

Alternates between evaluating the current policy using the Bellman expectation equation and improving it greedily until the policy stops changing.

**`PolicyIteration(mdp, bellman_tolerance)`**

| Argument            | Type    | Default | Description                                 |
|---------------------|---------|---------|---------------------------------------------|
| `mdp`               | MDP     |         | MDP instance to solve                       |
| `bellman_tolerance` | `float` | `0.01`  | Convergence threshold for policy evaluation |

**`find_optimal_policy(max_iter)`**

| Argument   | Type  | Default | Description                              |
|------------|-------|---------|------------------------------------------|
| `max_iter` | `int` | `99`    | Maximum number of policy iteration steps |

### Value Iteration

Applies the Bellman optimality equation directly each iteration. Equivalent to policy iteration with k=1 evaluation steps per improvement. Policy is extracted once at convergence.

**`ValueIteration(mdp, bellman_tolerance)`**

| Argument            | Type    | Default | Description                               |
|---------------------|---------|---------|-------------------------------------------|
| `mdp`               | MDP     |         | MDP instance to solve                     |
| `bellman_tolerance` | `float` | `0.01`  | Convergence threshold for value iteration |

**Examples**

```python
from samsara_rl.mdp.grid_world.grid_world_mdp import GridWorldMDP
from samsara_rl.planning.policy_iteration import PolicyIteration
from samsara_rl.planning.value_iteration import ValueIteration

mdp = GridWorldMDP()

policy = PolicyIteration(mdp, bellman_tolerance=0.001).find_optimal_policy(max_iter=50)
policy = ValueIteration(mdp, bellman_tolerance=0.001).find_optimal_policy()
```

---

## Model-Free Prediction

Model-free methods learn value functions directly from experience (sampled episodes) without access to the MDP's transition or reward dynamics.

### Monte Carlo

Every-visit Monte Carlo prediction estimates Q(s, a) from sampled returns. After each episode, the return G_t (discounted cumulative reward from time step t onward) is computed for every visited state-action pair, and the Q-table is updated using constant-alpha learning:

Q(s, a) <- Q(s, a) + α (G_t - Q(s, a))

If the same (s, a) pair appears multiple times in an episode, each occurrence triggers an update. Returns are computed in a fully vectorized pass using a cumulative-sum trick that avoids the standard reverse loop over time steps.

**`MonteCarloPolicyEvaluation(mdp, policy, alpha, gamma)`**

| Argument | Type    | Default | Description                              |
|----------|---------|---------|------------------------------------------|
| `mdp`    | MDP     |         | MDP instance to sample episodes from     |
| `policy` | `array` |         | Stochastic policy of shape `(S, A)`      |
| `alpha`  | `float` | `0.01`  | Learning rate for incremental Q updates  |
| `gamma`  | `float` | `1`     | Discount factor                          |

**`evaluate(max_iter)`**

| Argument   | Type  | Default | Description                          |
|------------|-------|---------|--------------------------------------|
| `max_iter` | `int` | `10000` | Number of episodes to sample from    |

### TD(λ)

TD(λ) learns Q(s, a) online using one-step bootstrapping with eligibility traces. After each step, the TD error is computed against the expected Q-value of the next state under the current policy, and all previously visited state-action pairs are updated proportionally to their eligibility:

δ = R + γ E_π[Q(S', ·)] - Q(S, A)

Q(s, a) <- Q(s, a) + α δ e(s, a)

Eligibility traces use the replacing variant — on each visit to (s, a), the trace is set to 1 rather than incremented. All traces decay by γλ at each time step. Traces are reset to zero between episodes.

**`TDPolicyEvaluation(mdp, policy, alpha, gamma, _lambda)`**

| Argument  | Type    | Default | Description                                    |
|-----------|---------|---------|------------------------------------------------|
| `mdp`     | MDP     |         | MDP instance to sample episodes from           |
| `policy`  | `array` |         | Stochastic policy of shape `(S, A)`            |
| `alpha`   | `float` | `0.01`  | Learning rate for incremental Q updates        |
| `gamma`   | `float` | `0.9`   | Discount factor                                |
| `_lambda` | `float` | `0.4`   | Trace decay parameter (0 = TD(0), 1 = TD(1))  |

**`evaluate(max_iter)`**

| Argument   | Type  | Default | Description                          |
|------------|-------|---------|--------------------------------------|
| `max_iter` | `int` | `1000`  | Number of episodes to sample from    |

**Examples**

```python
from samsara_rl.mdp.grid_world.grid_world_mdp import GridWorldMDP
from samsara_rl.prediction.monte_carlo import MonteCarloPolicyEvaluation
from samsara_rl.prediction.td import TDPolicyEvaluation
from samsara_rl.utils.policy.policy_utils import init_uniform_random

mdp = GridWorldMDP()
policy = init_uniform_random(mdp)

mc = MonteCarloPolicyEvaluation(mdp, policy, alpha=0.01, gamma=0.9)
mc.evaluate(max_iter=10000)

td = TDPolicyEvaluation(mdp, policy, alpha=0.01, gamma=0.9, _lambda=0.4)
td.evaluate(max_iter=10000)

# V(s) for the random policy (expected value over actions)
v_mc = mc.q.mean(axis=1).reshape(4, 4)
v_td = td.q.mean(axis=1).reshape(4, 4)
```

---

## Model-Free Control

Control algorithms learn an optimal policy by interleaving evaluation and improvement on every step. Both SARSA and Q-Learning build on the TD(λ) engine, using ε-greedy exploration to balance exploitation with discovery of new state-action pairs.

### SARSA

On-policy TD control. Bootstraps from a sampled next action A' drawn from the current policy — the name comes from the quintuple (S, A, R, S', A'). Because the bootstrap target reflects the exploratory policy, SARSA's Q values account for the cost of occasional random actions.

δ = R + γ Q(S', A') - Q(S, A)

**`Sarsa(mdp, alpha, gamma)`**

| Argument | Type    | Default | Description                              |
|----------|---------|---------|------------------------------------------|
| `mdp`    | MDP     |         | MDP instance to sample episodes from     |
| `alpha`  | `float` | `0.01`  | Learning rate for incremental Q updates  |
| `gamma`  | `float` | `0.9`   | Discount factor                          |

**`evaluate(max_iter)`**

| Argument   | Type  | Default | Description                          |
|------------|-------|---------|--------------------------------------|
| `max_iter` | `int` | `5000`  | Number of episodes to run            |

### Q-Learning

Off-policy TD control. Bootstraps from the greedy action max_a Q(S', a) regardless of the action actually taken. This means Q-Learning converges to the optimal Q* even while following an exploratory ε-greedy policy.

δ = R + γ max_a Q(S', a) - Q(S, A)

**`QLearning(mdp, alpha, gamma)`**

| Argument | Type    | Default | Description                              |
|----------|---------|---------|------------------------------------------|
| `mdp`    | MDP     |         | MDP instance to sample episodes from     |
| `alpha`  | `float` | `0.01`  | Learning rate for incremental Q updates  |
| `gamma`  | `float` | `0.9`   | Discount factor                          |

**`evaluate(max_iter)`**

| Argument   | Type  | Default | Description                          |
|------------|-------|---------|--------------------------------------|
| `max_iter` | `int` | `5000`  | Number of episodes to run            |

**Examples**

```python
from samsara_rl.mdp.grid_world.grid_world_gym import GridWorldMDP
from samsara_rl.control.tabular.sarsa import Sarsa
from samsara_rl.control.tabular.q_learning import QLearning

mdp = GridWorldMDP()

sarsa = Sarsa(mdp, alpha=0.01, gamma=0.9)
sarsa.evaluate(max_iter=5000)

ql = QLearning(mdp, alpha=0.01, gamma=0.9)
ql.evaluate(max_iter=5000)

# Optimal value per state (best action)
v_sarsa = sarsa.q.max(axis=1).reshape(4, 4)
v_ql = ql.q.max(axis=1).reshape(4, 4)
```

---

## Function Approximation

Tabular methods store one value per state-action pair — this breaks down when the state space is large or continuous (e.g. CartPole's 4D observation vector). Function approximation replaces the Q-table with a parameterized function Q(s, a; **w**) that generalizes across states.

### Linear Function Approximation

`LinearFunction` implements Q(s) = X(s)^T **W**, where X is a user-provided feature extraction function and **W** is a learned weight matrix. It exposes a PyTorch-style interface: forward pass via `__call__`, gradient computation via `backward()`, and parameter access via `params`.

For discrete environments, a one-hot encoding X(s) gives the linear approximator the same representational power as a tabular method — useful as a sanity check before moving to richer feature representations.

**`LinearFunction(feature_count, action_count, X, use_bias)`**

| Argument        | Type       | Default    | Description                                         |
|-----------------|------------|------------|-----------------------------------------------------|
| `feature_count` | `int`      |            | Number of input features (output dimension of X)    |
| `action_count`  | `int`      |            | Number of discrete actions                          |
| `X`             | `Callable` | `identity` | Feature extraction function: state → feature vector |
| `use_bias`      | `bool`     | `False`    | Whether to include a bias term per action           |

### Semi-Gradient TD(λ) Control

`TemporalDifferenceGradient` implements semi-gradient TD(λ) control with eligibility traces. On each step, the TD error is computed and used to update the function approximator's parameters in the direction of the gradient, scaled by eligibility traces that assign credit to recently visited state-action pairs.

The TD target function is configurable — SARSA and Q-Learning are implemented as thin subclasses that fix the target.

**`TemporalDifferenceGradient(mdp, alpha, gamma, q, _lambda)`**

| Argument  | Type             | Default  | Description                                    |
|-----------|------------------|----------|------------------------------------------------|
| `mdp`     | `gym.Env`        |          | Gymnasium-compatible environment               |
| `alpha`   | `float`          | `0.001`  | Learning rate                                  |
| `gamma`   | `float`          | `1`      | Discount factor                                |
| `q`       | `LinearFunction` |          | Function approximator                          |
| `_lambda` | `float`          | `0.2`    | Eligibility trace decay (0 = TD(0), 1 = MC)   |

### SARSA (Function Approximation)

On-policy control. Bootstraps from Q(S', A') where A' is the action actually taken under the current ε-greedy policy.

**`SarsaGradient(**kwargs)`** — accepts the same arguments as `TemporalDifferenceGradient`.

### Q-Learning (Function Approximation)

Off-policy control. Bootstraps from max_a Q(S', a), learning the optimal policy regardless of exploration behavior.

**`QLearningGradient(**kwargs)`** — accepts the same arguments as `TemporalDifferenceGradient`.

**Examples**

```python
import numpy as np
from samsara_rl.mdp.grid_world.grid_world_gym import GridWorldMDP
from samsara_rl.control.function_approximation.functions.linear import LinearFunction
from samsara_rl.control.function_approximation.sarsa import SarsaGradient

mdp = GridWorldMDP()

# One-hot encoding gives tabular-equivalent capacity
def one_hot(s):
    arr = np.zeros(16)
    arr[int(s)] = 1
    return arr

q_fn = LinearFunction(16, 4, one_hot)

# SARSA with function approximation
sarsa = SarsaGradient(mdp=mdp, gamma=0.999, q=q_fn, alpha=0.01)
sarsa.evaluate(max_iter=20000)

# Learned value per state
v = np.array([q_fn.W.value[s].max() for s in range(16)]).reshape(4, 4)
```

---

## Deep Q-Network

Deep Q-Networks (DQN) replace the linear function approximator with a neural network, enabling learning in high-dimensional continuous state spaces. Two key innovations stabilize training:

- **Experience Replay** — transitions are stored in a replay buffer and sampled in random mini-batches, breaking temporal correlations in the training data.
- **Target Network** — a frozen copy of the Q-network provides stable TD targets. It is periodically updated to match the online network.

The target computation strategy is configurable. Standard DQN uses the target network for both action selection and evaluation. **Double DQN** decouples these — the online network selects the action, and the target network evaluates it — reducing the maximization bias that causes Q-value overestimation and training instability.

**`DQNAgent(mdp, alpha, gamma, q, target, target_update_freq, epsilon, epsilon_decay, loss_fn, batch_size)`**

| Argument             | Type         | Default      | Description                                         |
|----------------------|--------------|--------------|-----------------------------------------------------|
| `mdp`                | `gym.Env`    |              | Gymnasium-compatible environment                    |
| `alpha`              | `float`      | `0.001`      | Learning rate for Adam optimizer                    |
| `gamma`              | `float`      | `1`          | Discount factor                                     |
| `q`                  | `nn.Module`  |              | Neural network mapping states to Q values           |
| `target`             | `object`     | `DQNTarget`  | Target computation strategy (`DQNTarget` or `DoubleDQNTarget`) |
| `target_update_freq` | `int`        | `1000`       | Training steps between target network swaps         |
| `epsilon`            | `float`      | `1`          | Initial exploration rate for ε-greedy               |
| `epsilon_decay`      | `float`      | `0.999`      | Multiplicative decay applied to epsilon each episode |
| `loss_fn`            | `Callable`   | `MSELoss`    | Loss function (e.g. `MSELoss`, `HuberLoss`)        |
| `batch_size`         | `int`        | `128`        | Number of transitions per training mini-batch       |

**Examples**

```python
import gymnasium as gym
from samsara_rl.control.dqn.dqn_agent import DQNAgent
from samsara_rl.control.function_approximation.batch.deep_q_network.targets.double_d_target import DoubleDQNTarget
from samsara_rl.control.function_approximation.functions.neural_networks.fully_connected import FullyConnected
from samsara_rl.mdp.cart_pole.scaled_cart_pole import ScaledCartPole

env = ScaledCartPole(gym.make("CartPole-v1"))
network = FullyConnected(4, 32, 2)

# Standard DQN
agent = DQNAgent(
    mdp=env, gamma=0.99, q=network, alpha=0.0001,
    log_dir="logs/dqn", experiment_name="cartpole_dqn",
)
agent.evaluate(max_iter=3000)

# Double DQN — swap the target strategy
agent = DQNAgent(
    mdp=env, gamma=0.99, q=network, alpha=0.0001,
    target=DoubleDQNTarget(),
    log_dir="logs/double_dqn", experiment_name="cartpole_double_dqn",
)
agent.evaluate(max_iter=3000)
```

For a full walkthrough with TensorBoard logging, decision surface visualization, and hyperparameter tuning, see the [Deep Q-Network tutorial notebook](examples/deep_q_networks/deep_q_tutorial.ipynb).

---

## Policy Gradient

Policy gradient methods learn a parameterized policy directly, rather than deriving it from a value function. The policy network outputs action probabilities via softmax, and gradient ascent maximizes the expected return. Unlike value-based methods (Q-Learning, DQN), policy gradients can naturally represent stochastic policies and scale to continuous action spaces.

### Monte Carlo Policy Gradient

Accumulates policy gradients over a batch of episodes before performing an optimizer step. For each episode, discounted returns are computed for every time step, and the policy gradient loss weights the log-probability of each taken action by its return. An optional running average baseline reduces variance by centering returns around their expected value.

**`MonteCarloPolicyGradient(mdp, alpha, gamma, policy_network, optimizer, episodes_per_update, use_advantage)`**

| Argument              | Type             | Default | Description                                                     |
|-----------------------|------------------|---------|-----------------------------------------------------------------|
| `mdp`                 | `gym.Env`        |         | Gymnasium-compatible environment                                |
| `alpha`               | `float`          |         | Learning rate                                                   |
| `gamma`               | `float`          |         | Discount factor                                                 |
| `policy_network`      | `nn.Module`      |         | Neural network that maps states to action logits                |
| `optimizer`           | `Optimizer`      | `Adam`  | Optimizer for the policy network                                |
| `episodes_per_update` | `int`            | `1`     | Number of episodes to accumulate gradients over before stepping |
| `use_advantage`       | `bool`           | `True`  | Subtract a running average baseline to reduce variance          |

### REINFORCE

REINFORCE (Williams, 1992) is a special case of Monte Carlo Policy Gradient where the optimizer steps after every episode (episodes_per_update=1).

**`Reinforce(mdp, alpha, gamma, policy_network, optimizer, use_advantage)`**

Accepts the same arguments as `MonteCarloPolicyGradient`, without `episodes_per_update`.

**Examples**

```python
import gymnasium as gym
from samsara_rl.control.function_approximation.batch.monte_carlo_policy_gradient.monte_carlo_policy_gradient import MonteCarloPolicyGradient
from samsara_rl.control.function_approximation.online.reinforce.reinforce import Reinforce
from samsara_rl.control.function_approximation.functions.neural_networks.fully_connected import FullyConnected
from samsara_rl.mdp.cart_pole.scaled_cart_pole import ScaledCartPole

env = ScaledCartPole(gym.make("CartPole-v1"))
network = FullyConnected(4, 32, 2)

# Monte Carlo Policy Gradient with batch of 32 episodes
agent = MonteCarloPolicyGradient(
    mdp=env, gamma=0.99, alpha=0.002, policy_network=network, episodes_per_update=32,
    log_dir="logs/mc_pg", experiment_name="cartpole_mcpg",
)
agent.evaluate(max_iter=3000)

# REINFORCE — updates every episode
agent = Reinforce(
    mdp=env, gamma=0.99, alpha=0.002, policy_network=network,
    log_dir="logs/reinforce", experiment_name="cartpole_reinforce",
)
agent.evaluate(max_iter=3000)
```

For a full walkthrough, see the [REINFORCE tutorial notebook](examples/reinforce/reinforce_cart_pole.ipynb).

---

## Actor-Critic

Actor-Critic methods maintain two separate function approximators that work together:

- **Actor (Policy Network)** — outputs a probability distribution over actions given a state, parameterized as π(a|s; θ). Actions are sampled from this distribution during training.
- **Critic (Value Network)** — estimates the state value V(s; w). Used to compute the advantage signal that guides policy updates.

On each episode, the critic computes TD targets and updates toward them via MSE loss:

**TD Target**: δ = R + γ V(S'; w)

**Critic Loss**: L_critic = (V(S; w) - δ)²

The advantage estimate tells the actor whether an action was better or worse than expected:

**Advantage**: A(S) = R + γ V(S'; w) - V(S; w)

The actor is updated using the policy gradient, scaled by the advantage:

**Policy Loss**: L_actor = -log(π(a|s; θ)) · A(S)

Positive advantage reinforces the action (makes it more likely), negative advantage discourages it. The negative sign converts gradient ascent into gradient descent for the optimizer.

V(S') must be **detached** from the computation graph when computing the TD target. Otherwise gradients flow through both V(S) and V(S'), causing the critic to push V(S) toward the target AND push V(S') away from it simultaneously. The advantage must also be detached before computing the policy loss — it is a fixed signal for the actor, not something to differentiate through.

**`ValueFunctionActorCritic(mdp, alpha, gamma, policy_network, value_network, policy_optimizer, value_optimizer, episodes_per_update)`**

| Argument              | Type        | Default | Description                                                     |
|-----------------------|-------------|---------|-----------------------------------------------------------------|
| `mdp`                 | `gym.Env`   |         | Gymnasium-compatible environment                                |
| `alpha`               | `float`     | `0.01`  | Learning rate (used as default if no optimizer provided)        |
| `gamma`               | `float`     | `0.9`   | Discount factor                                                 |
| `policy_network`      | `nn.Module` |         | Neural network that maps states to action logits                |
| `value_network`       | `nn.Module` |         | Neural network that maps states to a single value estimate      |
| `policy_optimizer`    | `Optimizer` | `Adam`  | Optimizer for the policy network                                |
| `value_optimizer`     | `Optimizer` | `Adam`  | Optimizer for the value network                                 |
| `episodes_per_update` | `int`       | `32`    | Number of episodes to accumulate gradients over before stepping |

The critic learning rate should be faster than the actor (1.5–3x) so the critic can provide accurate advantage estimates before the policy shifts too far.

**Examples**

```python
import gymnasium as gym
import torch
from samsara_rl.control.actor_critic.value_function_actor_critic import ValueFunctionActorCritic
from samsara_rl.functions.neural_networks.fully_connected import FullyConnected
from samsara_rl.mdp.cart_pole.scaled_cart_pole import ScaledCartPole

env = ScaledCartPole(gym.make("CartPole-v1"))
value_network = FullyConnected(4, 32, 1)
policy_network = FullyConnected(4, 32, 2)

agent = ValueFunctionActorCritic(
    mdp=env, gamma=0.9, alpha=0.025, episodes_per_update=32,
    value_network=value_network, policy_network=policy_network,
    value_optimizer=torch.optim.Adam(value_network.parameters(), lr=0.025 * 1.75),
    policy_optimizer=torch.optim.Adam(policy_network.parameters(), lr=0.025),
    log_dir="logs/actor_critic", experiment_name="cartpole_ac",
)
agent.evaluate(max_iter=3000)
```

For a full walkthrough with learning phase analysis and value surface visualization, see the [Actor-Critic tutorial notebook](examples/actor_critic/actor_critic.ipynb).

---

## Deep Dyna-Q

Adapted from [Deep Dyna-Q: Integrating Planning for Task-Completion Dialogue Policy Learning](https://arxiv.org/abs/1801.06176) (Peng et al., 2018). The original paper couples the Dyna-Q framework to a dialogue task with domain-specific components. This implementation extracts the core idea — learning a world model from real transitions and using it to generate simulated experience for planning — and generalizes it to work with any Gymnasium environment.

The agent extends DQN with three additional components:

1. **World Model** — a neural network trained to predict (next_state, reward, terminal) given (state, action). The `WorldModelInterpreter` abstraction decouples the model's raw output from how it is parsed, allowing the same agent to work with discrete state spaces (GridWorld) and continuous ones (CartPole).

2. **Simulated Experience Buffer** — after the world model is sufficiently trained (controlled by the `warmup` parameter), the agent generates simulated episodes by rolling out the world model from states sampled from the real replay buffer.

3. **Planning Loop** — the Q-network is trained on mini-batches from the simulated buffer, providing additional learning signal beyond real experience. The number of planning steps per real transition is controlled by `model_plan_steps`.

**`DeepDynaQ(mdp, world_model, world_model_interpreter, ...)`**

| Argument                  | Type                    | Default      | Description                                                        |
|---------------------------|-------------------------|--------------|--------------------------------------------------------------------|
| `mdp`                     | `gym.Env`               |              | Gymnasium-compatible environment                                   |
| `world_model`             | `nn.Module`             |              | Neural network predicting (next_state, reward, terminal)           |
| `world_model_interpreter` | `WorldModelInterpreter` |              | Parses world model output into state, reward, and terminal signals |
| `alpha`                   | `float`                 | `0.001`      | Learning rate for both Q-network and world model                   |
| `gamma`                   | `float`                 | `1`          | Discount factor                                                    |
| `q`                       | `nn.Module`             |              | Q-network mapping states to action values                          |
| `model_plan_steps`        | `int`                   | `5`          | Q-network training steps on simulated data per real transition     |
| `model_train_steps`       | `int`                   | `20`         | World model gradient steps per real transition                     |
| `warmup`                  | `int`                   | `20`         | Episodes before planning begins                                    |
| `wm_batch_size`           | `int`                   | `32`         | Mini-batch size for world model training                           |
| `state_loss`              | `Callable`              | `MSELoss`    | Loss for next-state prediction (use `CrossEntropyLoss` for discrete states) |

Inherits all parameters from `DQNAgent` (epsilon, target network, replay buffer, LR scheduling, etc.).

**Examples**

```python
import gymnasium as gym
import torch
from samsara_rl.control.dyna.deep_dyna_q import DeepDynaQ
from samsara_rl.functions.neural_networks.fully_connected import FullyConnected
from samsara_rl.functions.neural_networks.world_model_interpreter import WorldModelInterpreter
from samsara_rl.mdp.cart_pole.scaled_cart_pole import ScaledCartPole

env = ScaledCartPole(gym.make("CartPole-v1"))

# Q-network: 4 observations -> 2 actions
q_network = FullyConnected(4, 32, 2)

# World model: 4 observations + 2 one-hot action -> 6 outputs (4 next_state + reward + terminal)
world_model = FullyConnected(6, 32, 6, dtype=torch.float32)

# Interpreter for continuous state spaces
class CartPoleInterpreter(WorldModelInterpreter):
    def next_state_logits(self, output):
        return output[:, 0:4]
    def predicted_next_state(self, output):
        return output[:, 0:4]
    def predicted_reward(self, output):
        return output[:, 4]
    def predicted_terminal(self, output):
        return output[:, 5]
    def parse(self, output):
        return self.next_state_logits(output), self.predicted_reward(output), self.predicted_terminal(output)

agent = DeepDynaQ(
    mdp=env, gamma=0.99, alpha=0.0005, q=q_network,
    world_model=world_model,
    world_model_interpreter=CartPoleInterpreter(),
    model_plan_steps=5, model_train_steps=10, warmup=300,
    state_loss=torch.nn.MSELoss(),
    epsilon_episodes=800, epsilon_min=0.01,
    buffer_size=10000, target_update_freq=500,
    log_dir="logs/dyna_q", experiment_name="cartpole_dyna_q",
)
agent.evaluate(max_iter=2000)
```

For a full walkthrough with Q-surface visualization, world model analysis, and hyperparameter tuning, see the [Deep Dyna-Q tutorial notebook](examples/deep_dyna_q/DeepDynaQTutorial.ipynb).

---

## World Model Trainer

`WorldModelAgent` is a standalone agent for training a world model independently of any planning or control algorithm. It runs episodes using a provided policy, stores transitions in a replay buffer, and trains a neural network to predict (next_state, reward, terminal) given (state, action). The trained model can then be saved and loaded into planning agents like Deep Dyna-Q or Monte Carlo Search.

The world model is trained on three simultaneous objectives:

- **Next-state prediction** — configurable loss function (e.g. `CrossEntropyLoss` for discrete states, `MSELoss` for continuous)
- **Reward prediction** — MSE loss on the scalar reward signal
- **Terminal prediction** — binary cross-entropy with logits for terminal state classification

Training begins automatically once the replay buffer contains at least `batch_size` transitions. On each environment step, the latest transition is recorded and a training step is performed.

**`WorldModelAgent(mdp, world_model, world_model_interpreter, policy, loss_fn, ...)`**

| Argument                  | Type                    | Default | Description                                                        |
|---------------------------|-------------------------|---------|--------------------------------------------------------------------|
| `mdp`                     | `gym.Env`               |         | Gymnasium-compatible environment                                   |
| `world_model`             | `nn.Module`             |         | Neural network predicting (next_state, reward, terminal)           |
| `world_model_interpreter` | `WorldModelInterpreter` |         | Parses world model output into state, reward, and terminal signals |
| `policy`                  | `Policy`                |         | Policy used to collect experience                                  |
| `loss_fn`                 | `Callable`              |         | Loss function for next-state prediction                            |
| `alpha`                   | `float`                 | `0.001` | Learning rate for the world model optimizer                        |
| `batch_size`              | `int`                   | `128`   | Mini-batch size for world model training                           |
| `optimizer`               | `Optimizer`             | `Adam`  | Optimizer for the world model                                      |
| `buffer_size`             | `int`                   | `1000`  | Maximum capacity of the replay buffer                              |
| `save_path`               | `str`                   | `None`  | File path to save the trained world model weights on completion    |

**Examples**

```python
import gymnasium as gym
import torch
from samsara_rl.models.world_model_trainer import WorldModelAgent
from samsara_rl.functions.neural_networks.fully_connected import FullyConnected
from samsara_rl.functions.neural_networks.world_model_interpreter import WorldModelInterpreter
from samsara_rl.mdp.cart_pole.scaled_cart_pole import ScaledCartPole

env = ScaledCartPole(gym.make("CartPole-v1"))

# World model: 4 observations + 2 one-hot action -> 6 outputs (4 next_state + reward + terminal)
world_model = FullyConnected(6, 32, 6, dtype=torch.float32)

# Interpreter for continuous state spaces
class CartPoleInterpreter(WorldModelInterpreter):
    def next_state_logits(self, output):
        return output[:, 0:4]
    def predicted_next_state(self, output):
        return output[:, 0:4]
    def predicted_reward(self, output):
        return output[:, 4]
    def predicted_terminal(self, output):
        return output[:, 5]
    def parse(self, output):
        return self.next_state_logits(output), self.predicted_reward(output), self.predicted_terminal(output)

# Use a random policy for exploration
from samsara_rl.policy.epsilon_greedy import EpsilonGreedy
exploration_policy = EpsilonGreedy(lambda s: torch.zeros(s.shape[0], 2), epsilon=1.0, epsilon_decay=1.0)

agent = WorldModelAgent(
    mdp=env,
    world_model=world_model,
    world_model_interpreter=CartPoleInterpreter(),
    policy=exploration_policy,
    loss_fn=torch.nn.MSELoss(),
    alpha=0.001,
    batch_size=64,
    buffer_size=10000,
    save_path="world_model.pt",
    log_dir="logs/world_model", experiment_name="cartpole_wm",
)
agent.evaluate(max_iter=500)

# Load the trained model into a planning agent
trained_model = FullyConnected(6, 32, 6, dtype=torch.float32)
trained_model.load_state_dict(torch.load("world_model.pt"))
```

---

## Monte Carlo Search

Monte Carlo Search is not a standalone RL algorithm — it is a forward search planning subroutine used as a component within model-based agents. Given a learned world model and a rollout policy, it evaluates candidate actions by simulating multiple stochastic rollouts from the current state and averaging their discounted returns.

The implementation is fully vectorized: all actions and rollouts are evaluated in parallel using batched tensor operations rather than nested loops. For each action in the action space, the search runs `budget` rollouts of up to `depth` steps. The first action is the candidate being evaluated; subsequent actions are selected by the rollout policy. The world model predicts the next state, reward, and terminal signal at each step. Rollouts terminate early if the model predicts a terminal state. The average discounted return across all rollouts gives the estimated value of each action.

**`MonteCarloSearch(policy, model, world_model_interpreter)`**

| Argument                  | Type                    | Description                                                        |
|---------------------------|-------------------------|--------------------------------------------------------------------|
| `policy`                  | `Callable`              | Rollout policy mapping state to action, used after the initial candidate action |
| `model`                   | `nn.Module`             | Learned world model predicting (next_state, reward, terminal)      |
| `world_model_interpreter` | `WorldModelInterpreter` | Parses world model output into state, reward, and terminal signals |

**`plan(state, actions, depth, budget, gamma)`**

| Argument  | Type               | Default | Description                                          |
|-----------|--------------------|---------|------------------------------------------------------|
| `state`   | `Tensor`           |         | Current state to plan from                           |
| `actions` | `spaces.Discrete`  |         | Discrete action space to search over                 |
| `depth`   | `int`              |         | Maximum simulation depth per rollout                 |
| `budget`  | `int`              |         | Number of rollouts to average per action             |
| `gamma`   | `float`            | `1`     | Discount factor for future rewards (0 < gamma <= 1)  |

**Examples**

```python
import torch
import torch.nn.functional as F
from samsara_rl.search.monte_carlo_search import MonteCarloSearch

# Assumes a trained world model and interpreter (see Deep Dyna-Q for world model details)
mc_search = MonteCarloSearch(rollout_policy, trained_world_model, interpreter)

state = F.one_hot(torch.tensor(current_state), num_classes=16)
action_values = mc_search.plan(
    state=state,
    actions=env.action_space,
    depth=8,
    budget=30,
    gamma=0.99,
)
best_action = torch.argmax(action_values).item()
```

---

## Monte Carlo Tree Search

Monte Carlo Tree Search (MCTS) extends Monte Carlo Search by building a persistent search tree that accumulates statistics across simulations rather than discarding each rollout. The tree supports both deterministic and stochastic environments — each action edge maintains a dictionary of observed next-state outcomes keyed by state bytes, so when the world model produces a different next state the tree branches into a separate child node rather than collapsing into an existing one. In deterministic environments each action leads to exactly one child; in stochastic environments the same action can branch into multiple children, and the action's Q-value naturally converges to the correct expectation over outcomes via the incremental mean update.

> **Note:** This MCTS implementation operates over **discrete action spaces** only (`gymnasium.spaces.Discrete`). It does not support continuous action spaces and does not perform any discretization. "Stochastic" here refers to environment stochasticity (the same action producing different outcomes), not continuous control.

Whether the tree actually branches depends on the supplied world model and interpreter. If the interpreter takes argmax of the model's output (deterministic), the same (state, action) pair always produces the same next state and the tree behaves like standard MCTS. If the interpreter samples from the model's predicted distribution (stochastic), repeated calls can produce different outcomes and the tree branches accordingly.

Each simulation runs four phases:

1. **Selection** — walk down the tree using a tree policy until reaching an untried action or an unseen next-state outcome.
2. **Expansion** — query the world model for the transition and attach a new child node to the tree.
3. **Rollout** — estimate the new node's value by sampling an action from the rollout policy and delegating simulation to `MonteCarloSearch`.
4. **Backpropagation** — propagate the discounted return back up the traversed path, updating each action's running average Q-value.

Like Monte Carlo Search, MCTS is not a standalone RL algorithm — it is a planning subroutine that requires a pre-trained world model. Terminal states are handled throughout the pipeline: selection stops at terminal nodes, expansion sets reward to zero for terminal children, and rollout skips simulation for terminal states.

### Tree Policy

The tree policy controls action selection during the selection phase — it decides which branch to follow at each node in the tree. The `tree_policy` argument accepts any callable with the signature `(StateNode) -> int`, where the return value is the integer action index to take. This makes it straightforward to swap in alternative selection strategies (e.g. Thompson Sampling, ε-greedy tree selection) without modifying the search algorithm.

The default tree policy is **Upper Confidence Bound (UCB1)**, which balances exploitation (choosing actions with high estimated value) against exploration (choosing actions that have been tried fewer times). For each action *a* at a node with total visit count *N*, UCB1 computes:

$$\text{UCB}(a) = \bar{Q}_{\text{norm}}(a) + c \sqrt{\frac{\ln N}{n(a)}}$$

The first term is the **exploitation** component — the normalised Q-value of the action. The second term is the **exploration bonus** — it grows when an action has been selected fewer times relative to the total visits at that node. The constant *c* (default √2) controls the trade-off: higher *c* favours exploration, lower *c* favours exploitation.

Q-values are normalised to [0, 1] using min-max scaling per node before computing UCB. Without normalisation, the exploration bonus can become negligible when raw Q-values are large, causing the search to exploit a single action almost exclusively. Normalisation ensures the exploration term remains meaningful regardless of reward scale. When all Q-values are equal, normalisation is skipped to avoid division by zero.

Untried actions (visit count = 0) receive infinite UCB and are always selected first, guaranteeing every action is tried at least once before the tree policy begins trading off exploitation and exploration.

**`MonteCarloTreeSearch(policy, model, world_model_interpreter, tree_policy)`**

| Argument                  | Type                    | Default | Description                                                        |
|---------------------------|-------------------------|---------|--------------------------------------------------------------------|
| `policy`                  | `Callable`              |         | Rollout policy mapping state tensors to actions                    |
| `model`                   | `nn.Module`             |         | Learned world model predicting (next_state, reward, terminal)      |
| `world_model_interpreter` | `WorldModelInterpreter` |         | Parses world model output into state, reward, and terminal signals |
| `tree_policy`             | `Callable[[StateNode], int]` | `UCB`   | Tree policy: given a `StateNode`, returns an integer action index. Any callable matching this signature can replace UCB |

**`plan(state, actions, depth, budget, gamma, format_state)`**

| Argument       | Type               | Default | Description                                              |
|----------------|--------------------|---------|----------------------------------------------------------|
| `state`        | `Tensor`           |         | Current state to plan from                               |
| `actions`      | `spaces.Discrete`  |         | Discrete action space to search over                     |
| `depth`        | `int`              |         | Maximum rollout depth per simulation                     |
| `budget`       | `int`              |         | Number of simulations to run                             |
| `gamma`        | `float`            | `1`     | Discount factor for future rewards (0 < gamma <= 1)      |
| `format_state` | `Callable`         | `None`  | Optional formatter for human-readable state display      |

**Examples**

```python
import torch
import torch.nn.functional as F
from samsara_rl.search.monte_carlo_tree_search.monte_carlo_tree_search import MonteCarloTreeSearch

# Assumes a trained world model and interpreter (see Deep Dyna-Q for world model details)
mcts = MonteCarloTreeSearch(rollout_policy, trained_world_model, interpreter)

state = F.one_hot(torch.tensor(current_state), num_classes=16).to(dtype=torch.float32)
action_values = mcts.plan(
    state=state,
    actions=env.action_space,
    depth=8,
    budget=50,
    gamma=0.99,
    format_state=lambda s: str(torch.argmax(s).item()),
)
best_action = torch.argmax(action_values).item()
```

---

## Neural Monte Carlo Tree Search

Neural MCTS extends standard MCTS in two ways: replacing random rollouts with a **value network** and replacing UCB with **PUCT (Predictor + Upper Confidence bound for Trees)**. Random rollouts are unbiased but high-variance — many simulations are needed before estimates converge. A value network trades that variance for approximation bias: a single forward pass gives a leaf estimate that is only as good as the network, but is fast and low-variance. PUCT adds a **policy prior** from the same network to bias tree exploration toward promising actions.

Both come from a single joint **value-policy network** that returns two outputs: policy logits over actions and a scalar value estimate. The policy head guides which branches to explore; the value head evaluates newly expanded states.

Like standard MCTS, Neural MCTS is a planning subroutine — not a standalone RL algorithm. It requires a pre-trained world model and value-policy network. It is the search backbone used by AlphaZero-style agents.

### How It Differs from Standard MCTS

| Phase | Standard MCTS | Neural MCTS |
|-------|--------------|-------------|
| **Selection** | UCB — balances Q-value exploitation with visit-count exploration | PUCT — same balance, but weighted by a learned policy prior |
| **Expansion** | Same — query world model for transition | Same |
| **Rollout** | Random policy simulates forward through world model | Value network provides instant leaf estimate (no simulation) |
| **Backpropagation** | Same — propagate discounted return up the trajectory | Same |

### PUCT: Policy-Guided Tree Selection

Standard UCB selects actions based only on how well they have performed in past simulations and how under-explored they are. PUCT adds a third signal: *how much would a trained policy network want to take this action?* The full PUCT formula:

$$\text{PUCT}(a) = \bar{Q}_{\text{norm}}(a) + c \cdot \pi(a \mid s) \cdot \frac{\sqrt{N}}{1 + n(a)}$$

Where:
- $\bar{Q}_{\text{norm}}(a)$ is the action's mean Q-value, normalised to $[-1, 1]$ via min-max scaling
- $c$ is the exploration constant (`explore_bonus`)
- $\pi(a \mid s)$ is the policy prior from the value-policy network (softmax over logits)
- $N$ is the total visit count at this state node
- $n(a)$ is the visit count for action $a$

**Compare with standard UCB:**

$$\text{UCB}(a) = \bar{Q}_{\text{norm}}(a) + c \sqrt{\frac{\ln N}{n(a)}}$$

The key difference is the $\pi(a \mid s)$ term — it scales the entire exploration bonus for each action by the network's prior belief about that action's promise. Actions the policy network favours get more exploration budget; actions it thinks are weak get less. This makes the search more efficient because it spends simulation budget where it matters most, rather than uniformly across all actions.

**Q-value normalisation:** Raw Q-values are normalised to $[-1, 1]$ using min-max scaling before computing PUCT scores. Without normalisation, the exploration bonus can become negligible when raw Q-values are large (e.g. values around $-2.1$ to $-2.2$ compress to nearly identical scores under tanh, destroying action-value differences). Min-max normalisation preserves relative differences regardless of reward scale.

### Value Network Rollout

Instead of simulating forward with a random policy, Neural MCTS queries the value head for a single-pass leaf estimate:

```
if not terminal:
    V(s) = value_network(state)
else:
    V(s) = 0
```

Early in training the value network is untrained, so these estimates are noise. As the network learns from real experience, rollout estimates improve, which in turn improves search quality.

### Implementation Details

**Gradient isolation:** Both PUCT selection and value network rollout run under `@torch.no_grad()`. The network is queried in inference mode during search; training happens separately.

**Swappable tree policy:** PUCT is the default, but `NeuralMCTS` accepts any callable with the signature `(StateNode) -> int` via the `tree_policy` argument, following the same interface as standard MCTS.

**`NeuralMCTS(policy_value_network, model, world_model_interpreter, tree_policy, explore_bonus)`**

| Argument                  | Type                         | Default | Description                                                        |
|---------------------------|------------------------------|---------|--------------------------------------------------------------------|
| `policy_value_network`    | `nn.Module`                  |         | Joint network returning `(policy_logits, value)` tuple             |
| `model`                   | `nn.Module`                  |         | Learned world model predicting (next_state, reward, terminal)      |
| `world_model_interpreter` | `WorldModelInterpreter`      |         | Parses world model output into state, reward, and terminal signals |
| `tree_policy`             | `Callable[[StateNode], int]` | `PUCT`  | Tree policy for action selection during search                     |
| `explore_bonus`           | `float`                      | `1`     | Exploration constant *c* passed to PUCT (ignored if custom tree_policy provided) |

**`plan(state, actions, depth, budget, gamma)`** — identical interface to `MonteCarloTreeSearch.plan`.

**Examples**

```python
import torch
import torch.nn.functional as F
from samsara_rl.search.neural_mcts.neural_mcts import NeuralMCTS

# Assumes a trained world model, interpreter, and value-policy network
# The value-policy network must return a (policy_logits, value) tuple
neural_mcts = NeuralMCTS(
    policy_value_network=value_policy_net,
    model=trained_world_model,
    world_model_interpreter=interpreter,
    explore_bonus=1,
)

state = F.one_hot(torch.tensor(current_state), num_classes=16).to(dtype=torch.float64)
action_estimates = neural_mcts.plan(
    state=state,
    actions=env.action_space,
    depth=2,
    budget=50,
)
# action_estimates[0] = Q-values per action, action_estimates[1] = visit counts per action
best_action = action_estimates[1].argmax().item()  # select most-visited action
```

---

## AlphaZero

AlphaZero combines Neural MCTS with a two-headed network — a **policy head** (action logits) and a **value head** (scalar state estimate) — that starts random and improves through self-play.

### Simulation

At each step the agent runs Neural MCTS from the current state. The search is entirely internal — the world model simulates transitions, PUCT queries the policy head to guide exploration, and the value head evaluates leaf nodes — no real environment interaction occurs. The search produces visit counts per action, and the agent samples an action proportionally: $\pi(a) = \frac{N(a)}{\sum_b N(b)}$. The state and visit count distribution are recorded in a per-episode buffer.

After sampling, the agent takes the selected action in the **real** environment and receives the actual reward. This is the only point where real data enters the system — everything inside the search tree is simulated.

### Training

When an episode ends, discounted returns are computed from the real rewards:

$$G_t = \sum_{k=0}^{T-t} \gamma^k r_{t+k}$$

After the episode ends, the transitions $(s_t, \pi_{\text{mcts},t}, G_t)$ are stored in a **global replay buffer** that accumulates data across episodes. Training samples mini-batches from this buffer and applies two losses:

- **Value loss** (default: MSE): train the value head to predict $G_t$ from state $s$
- **Policy loss** (default: cross-entropy): train the policy head to match $\pi_{\text{mcts}}$, the MCTS visit count distribution

Gradients accumulate over `gradient_update_interval` episodes (loss scaled by $\frac{1}{N}$), with the optimizer stepping only when the interval is reached.

### Bootstrapping from Nothing

The value head learns accurate returns first for states near terminal rewards, where the discounted return $G_t$ is a short, low-variance signal. As those estimates improve, the search produces better visit counts at nearby states, which the policy head learns to match. The improved policy prior makes PUCT explore more effectively, which produces better value targets further from terminal states. This cycle repeats and the learning signal propagates outward through the state space.

An optional `action_selector` can override proportional sampling (e.g. temperature scaling based on episode depth). Different environments benefit from different exploration schedules, so this is left as an injection point for domain-specific tuning.

**`AlphaZero(value_policy_network, model, world_model_interpreter, mdp, ...)`**

| Argument                    | Type                    | Default            | Description                                                        |
|-----------------------------|-------------------------|--------------------|--------------------------------------------------------------------|
| `value_policy_network`      | `nn.Module`             |                    | Joint network returning `(policy_logits, value)` tuple             |
| `model`                     | `nn.Module`             |                    | Learned world model predicting (next_state, reward, terminal)      |
| `world_model_interpreter`   | `WorldModelInterpreter` |                    | Parses world model output into state, reward, and terminal signals |
| `mdp`                       | `gym.Env`               |                    | Gymnasium-compatible environment                                   |
| `alpha`                     | `float`                 | `0.01`             | Learning rate                                                      |
| `gamma`                     | `float`                 | `0.9`              | Discount factor for computing returns                              |
| `search_budget`             | `int`                   | `10`               | Number of MCTS simulations per action selection                    |
| `buffer_size`               | `int`                   | `1000`             | Capacity of the per-episode replay buffer                          |
| `batch_size`                | `int`                   | `64`               | Mini-batch size for training                                       |
| `value_loss`                | `nn.Module`             | `MSELoss`          | Loss function for the value head                                   |
| `policy_loss`               | `nn.Module`             | `CrossEntropyLoss` | Loss function for the policy head                                  |
| `optimizer`                 | `Optimizer`             | `Adam`             | Optimizer for the value-policy network                             |
| `gradient_update_interval`  | `int`                   | `10`               | Episodes between optimizer steps                                   |
| `action_selector`           | `Callable`              | `None`             | Optional action selection override; receives (visit_counts, depth) |

**Examples**

```python
import torch
import torch.nn as nn
from samsara_rl.control.alpha_zero import AlphaZero

# Value-policy network: returns (policy_logits, value) tuple
class ValuePolicyNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, dtype=torch.float64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim, dtype=torch.float64)

    def forward(self, x):
        out = self.relu(self.fc1(x))
        out = self.fc2(out)
        return out[:, :-1], out[:, -1:]  # (policy_logits, value)

# Assumes a trained world model and interpreter (see World Model Trainer)
agent = AlphaZero(
    mdp=env,
    model=trained_world_model,
    world_model_interpreter=interpreter,
    value_policy_network=ValuePolicyNetwork(16, 32, 5),  # 4 actions + 1 value
    alpha=0.001,
    gamma=0.99,
    search_budget=40,
    gradient_update_interval=10,
)
agent.evaluate(max_iter=1000)
```
