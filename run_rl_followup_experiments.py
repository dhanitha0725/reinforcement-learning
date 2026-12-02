"""Evaluate four course-simulator experiments without changing agent defaults."""

import json
from argparse import ArgumentParser
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_harness as harness
from bandit_agent import Agent as Bandit
from compare_bandits import evaluate as evaluate_bandit
from optimize_phase2 import AGENTS, evaluate as evaluate_mdp


BANDIT_DEV = range(910_000, 910_100)
BANDIT_TEST = range(920_000, 920_300)
MDP_DEV = range(440_000, 440_060)
MDP_TEST = range(450_000, 450_200)
DEV_RNG = (12345, 37, 97)
TEST_RNG = (12345, 43, 83, 127, 181)
OFFICIAL_EPISODES = harness.MDP_N_TRAIN_EPISODES
OFFICIAL_MARKETS = range(harness.MDP_EVAL_SEED_START,
                         harness.MDP_EVAL_SEED_START + harness.MDP_N_EVAL_EPISODES)


class DecayingBandit(Bandit):
    """Linearly reduce epsilon across the decision horizon."""

    def __init__(self, n_arms, *, start, end):
        super().__init__(n_arms, epsilon=start)
        self.start = start
        self.end = end
        self.pulls = 0

    def select_arm(self):
        progress = min(self.pulls / (harness.BANDIT_N_PULLS - 1), 1)
        self.epsilon = self.start + progress * (self.end - self.start)
        return super().select_arm()

    def update(self, arm, reward):
        super().update(arm, reward)
        self.pulls += 1


@dataclass
class Variant:
    label: str
    settings: dict = field(default_factory=dict)
    episodes: int = OFFICIAL_EPISODES
    risk_penalty: float = 0.0


def variant_class(base, variant):
    """Set the episode budget and optionally shape rewards inside the learner."""

    class ExperimentalAgent(base):
        TRAINING_EPISODES = variant.episodes

        def start_episode(self):
            super().start_episode()
            self.value = self.peak = 1.0
            self.worst_drawdown = 0.0

        def update(self, state, action, reward, next_state, done):
            if variant.risk_penalty:
                # TradingEnv divides daily P&L by the previous value + 1e-9.
                self.value += reward * (self.value + 1e-9)
                self.peak = max(self.peak, self.value)
                worst = max(self.worst_drawdown, 1.0 - self.value / self.peak)
                reward -= variant.risk_penalty * (worst - self.worst_drawdown)
                self.worst_drawdown = worst
            super().update(state, action, reward, next_state, done)

    return ExperimentalAgent


def mdp_runs(agent, variant, markets, exploration_seeds):
    pin = harness._pin_agent_randomness
    results, scores = [], []
    for seed in exploration_seeds:
        with patch.multiple(harness, MDP_N_TRAIN_EPISODES=variant.episodes,
                            MDP_EVAL_SEED_START=markets.start,
                            MDP_N_EVAL_EPISODES=len(markets),
                            _pin_agent_randomness=lambda: pin(seed)):
            metrics, episode_scores = evaluate_mdp(variant_class(agent, variant), variant.settings)
        results.append(metrics)
        scores.append(episode_scores)
    mean = {key: float(np.mean([row[key] for row in results]))
            for key in results[0] if key != "phase"}
    return mean, np.asarray(scores)


def paired(challenger, control):
    differences = challenger - control
    per_market = differences.mean(axis=0)
    rng = np.random.default_rng(42)
    sampled = rng.integers(len(per_market), size=(10_000, len(per_market)))
    interval = np.quantile(per_market[sampled].mean(axis=1), [0.025, 0.975])
    return dict(mean=float(per_market.mean()), ci95=interval.tolist(),
                gains_by_exploration_seed=differences.mean(axis=1).tolist())


def bandit_experiment():
    controls = (Bandit, {})
    candidates = [dict(start=start, end=end) for start, end in
                  [(0.03, 0.01), (0.04, 0.005), (0.05, 0.01), (0.10, 0.01)]]
    trials = [dict(settings=settings,
                   score=evaluate_bandit(DecayingBandit, settings, BANDIT_DEV)["score"])
              for settings in candidates]
    winner = max(trials, key=lambda row: row["score"])
    challenger = (DecayingBandit, winner["settings"])
    control_dev = evaluate_bandit(*controls, BANDIT_DEV)["score"]
    control_test = evaluate_bandit(*controls, BANDIT_TEST)
    challenger_test = evaluate_bandit(*challenger, BANDIT_TEST)
    print(f"Bandit decay: {winner['settings']}, fresh "
          f"{control_test['score']:.5f} -> {challenger_test['score']:.5f}", flush=True)
    return dict(trials=trials, winner=winner, control_dev=control_dev,
                fresh_control=control_test, fresh_challenger=challenger_test,
                comparison=paired(np.asarray([challenger_test["per_seed_rewards"]]),
                                  np.asarray([control_test["per_seed_rewards"]])),
                official_control=harness.run_bandit_eval(*controls),
                official_challenger=harness.run_bandit_eval(*challenger))


def mdp_experiments():
    experiments = {
        "fixed exploration": [Variant(f"fixed {rate:.0%}", dict(start_epsilon=rate, end_epsilon=rate))
                              for rate in (0.05, 0.10, 0.20)],
        "training length": [Variant(f"{count} episodes", episodes=count)
                            for count in (150, 450, 600)],
        "drawdown reward shaping": [Variant(f"drawdown weight {weight}", risk_penalty=weight)
                                    for weight in (0.25, 0.50, 1.00)],
    }
    results = {}
    control = Variant("committed settings")
    for name, agent in AGENTS.items():
        control_dev, _ = mdp_runs(agent, control, MDP_DEV, DEV_RNG)
        control_fresh, control_scores = mdp_runs(agent, control, MDP_TEST, TEST_RNG)
        control_official = harness.run_mdp_eval(agent)
        trials = {}
        for experiment, variants in experiments.items():
            evaluated = []
            for variant in variants:
                metrics, scores = mdp_runs(agent, variant, MDP_DEV, DEV_RNG)
                evaluated.append(dict(variant=vars(variant), metrics=metrics,
                                      scores_by_exploration_seed=scores.mean(axis=1).tolist()))
            winner = max(evaluated, key=lambda row: row["metrics"]["score"])
            selected = Variant(**winner["variant"])
            fresh, scores = mdp_runs(agent, selected, MDP_TEST, TEST_RNG)
            official, _ = mdp_runs(agent, selected, OFFICIAL_MARKETS, (12345,))
            trials[experiment] = dict(trials=evaluated, winner=winner, fresh=fresh,
                                      comparison=paired(scores, control_scores),
                                      official_seed_metrics=official,
                                      official_budget=selected.episodes == OFFICIAL_EPISODES)
            print(f"{name} {experiment}: {selected.label}, fresh "
                  f"{control_fresh['score']:.5f} -> {fresh['score']:.5f}", flush=True)
        results[name] = dict(control_dev=control_dev, control_fresh=control_fresh,
                             control_official=control_official, experiments=trials)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-sarsa", action="store_true",
                        help="Repeat the fixed 20%% SARSA comparison on a new set")
    if parser.parse_args().confirm_sarsa:
        confirm_sarsa()
        return
    data = {
        "bandit_dev_seed_start_count": [BANDIT_DEV.start, len(BANDIT_DEV)],
        "bandit_test_seed_start_count": [BANDIT_TEST.start, len(BANDIT_TEST)],
        "mdp_dev_seed_start_count": [MDP_DEV.start, len(MDP_DEV)],
        "mdp_test_seed_start_count": [MDP_TEST.start, len(MDP_TEST)],
        "mdp_dev_exploration_seeds": DEV_RNG,
        "mdp_test_exploration_seeds": TEST_RNG,
        "bandit": bandit_experiment(),
        "mdp": mdp_experiments(),
    }
    output = Path(__file__).with_name("rl_followup_results.json")
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def confirm_sarsa():
    """Repeat the promising fixed-exploration comparison without another search."""
    markets = range(460_000, 460_300)
    seeds = (31, 67, 101, 149, 199)
    control = Variant("committed settings")
    fixed = Variant("fixed 20%", dict(start_epsilon=0.20, end_epsilon=0.20))
    control_metrics, control_scores = mdp_runs(AGENTS["SARSA"], control, markets, seeds)
    fixed_metrics, fixed_scores = mdp_runs(AGENTS["SARSA"], fixed, markets, seeds)
    result = dict(market_seed_start_count=[markets.start, len(markets)], exploration_seeds=seeds,
                  control=control_metrics, fixed=fixed_metrics,
                  comparison=paired(fixed_scores, control_scores))
    output = Path(__file__).with_name("rl_followup_sarsa_replication.json")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Repeated SARSA comparison: {control_metrics['score']:.5f} -> {fixed_metrics['score']:.5f}")


if __name__ == "__main__":
    main()
