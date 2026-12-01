"""Tabular SARSA for the trading simulator."""

import numpy as np

from agent_base import MDPAgent


class Agent(MDPAgent):
    """Learn from the next action the policy will actually take."""

    TRAINING_EPISODES = 300

    def __init__(self, n_states: int, n_actions: int, *, alpha: float = 0.02,
                 gamma: float = 0.99, start_epsilon: float = 0.5,
                 end_epsilon: float = 0.05, decay: str = "quadratic",
                 share_actions: bool = False, visits_per_decay: int | None = 20):
        if not 0 <= end_epsilon <= start_epsilon <= 1:
            raise ValueError("Expected 0 <= end_epsilon <= start_epsilon <= 1")
        if decay not in ("linear", "quadratic"):
            raise ValueError("decay must be 'linear' or 'quadratic'")
        super().__init__(n_states, n_actions)
        self.alpha = alpha
        self.gamma = gamma
        self.start_epsilon = start_epsilon
        self.end_epsilon = end_epsilon
        self.decay = decay
        self.share_actions = share_actions
        # Shared columns represent resulting positions: flat or invested.
        self.Q = np.zeros((n_states, 2 if share_actions else n_actions))
        if visits_per_decay is not None and visits_per_decay <= 0:
            raise ValueError("visits_per_decay must be positive")
        self.visits_per_decay = visits_per_decay
        self._visits = np.zeros(self.Q.shape, dtype=int) if visits_per_decay else None
        self._rng = np.random.default_rng()
        self._episode_index = -1
        self._epsilon = start_epsilon
        self._is_eval = False
        self._next_action: int | None = None

    def start_episode(self) -> None:
        self._next_action = None
        self._episode_index += 1
        progress = min(self._episode_index / (self.TRAINING_EPISODES - 1), 1.0)
        if self.decay == "quadratic":
            progress = 1.0 - (1.0 - progress) ** 2
        self._epsilon = (1.0 - progress) * self.start_epsilon + progress * self.end_epsilon

    def set_eval_mode(self, is_eval: bool) -> None:
        self._next_action = None
        self._is_eval = is_eval

    def _choose_action(self, state: int) -> int:
        if not self._is_eval and self._rng.random() < self._epsilon:
            choice = int(self._rng.integers(self.Q.shape[1]))
        else:
            choice = int(np.argmax(self.Q[state]))
        return 2 * choice if self.share_actions else choice

    def act(self, state: int) -> int:
        if self._next_action is not None:
            action = self._next_action
            self._next_action = None
            return action
        return self._choose_action(state)

    def update(self, state: int, action: int, reward: float,
               next_state: int | None, done: bool) -> None:
        if self._is_eval:
            return
        target = reward
        if done:
            self._next_action = None
        else:
            # The harness calls act() next. Reuse this action so the update
            # and the actual next step use the same exploration choice.
            self._next_action = self._choose_action(next_state)
            next_column = self._value_column(next_state, self._next_action)
            target += self.gamma * self.Q[next_state, next_column]
        column = self._value_column(state, action)
        rate = self.alpha
        if self._visits is not None:
            visits = self._visits[state, column]
            rate /= (1 + visits / self.visits_per_decay) ** 0.5
            self._visits[state, column] += 1
        self.Q[state, column] += rate * (target - self.Q[state, column])

    def _value_column(self, state: int, action: int) -> int:
        if not self.share_actions:
            return action
        # Hold leaves the current position, encoded in the last state bit.
        return state % 2 if action == 1 else action // 2
