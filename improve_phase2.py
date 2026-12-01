"""Compare action sharing and tune both Phase 2 agents with random search."""

import csv
import json
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_harness as harness
from baseline_agents import QLearningReferenceAgent
from optimize_phase2 import AGENTS, evaluate


CURRENT = {
    "Q-learning": dict(alpha=0.02, gamma=0.99, start_epsilon=0.50,
                       end_epsilon=0.10, decay="linear", share_actions=False,
                       visits_per_decay=None),
    "SARSA": dict(alpha=0.02, gamma=0.99, start_epsilon=0.50,
                  end_epsilon=0.05, decay="quadratic", share_actions=False,
                  visits_per_decay=None),
}
DEVELOPMENT = range(410_000, 410_040)
CONFIRMATION = range(420_000, 420_200)
SHORTLIST_SEEDS = (12345, 17, 71, 103)
CONFIRMATION_SEEDS = (12345, 29, 59, 137, 211)


def run(agent, settings, markets, seed):
    pin = harness._pin_agent_randomness
    with patch.multiple(harness, MDP_EVAL_SEED_START=markets.start,
                        MDP_N_EVAL_EPISODES=len(markets),
                        _pin_agent_randomness=lambda: pin(seed)):
        return evaluate(agent, settings)


def sample_settings():
    rng = np.random.default_rng(20261129)
    for _ in range(20):
        start = float(rng.uniform(0.10, 0.80))
        settings = dict(
            alpha=float(np.exp(rng.uniform(np.log(0.003), np.log(0.10)))),
            gamma=float(1 - np.exp(rng.uniform(np.log(0.001), np.log(0.10)))),
            start_epsilon=start,
            end_epsilon=float(rng.uniform(0, min(0.20, start))),
            decay=str(rng.choice(["linear", "quadratic"])),
        )
        for shared in (False, True):
            yield dict(**settings, share_actions=shared, visits_per_decay=None)


def average(runs):
    numeric = [key for key in runs[0] if key != "phase"]
    return {key: float(np.mean([result[key] for result in runs])) for key in numeric}


def tune(visit_decay):
    rows, winners = [], {}
    for name, agent in AGENTS.items():
        if visit_decay:
            settings_list = [CURRENT[name]] + [
                dict(CURRENT[name], alpha=alpha, visits_per_decay=visits)
                for alpha, visits in product((0.02, 0.05, 0.10), (20, 100, 400))
            ]
        else:
            settings_list = [CURRENT[name], dict(CURRENT[name], share_actions=True),
                             *sample_settings()]
        trials = []
        for index, settings in enumerate(settings_list):
            metrics, _ = run(agent, settings, DEVELOPMENT, SHORTLIST_SEEDS[0])
            trial = dict(algorithm=name, trial=index, **settings, **metrics,
                         shortlist_score="", shortlist_seed_scores="")
            trials.append(trial)
            if index < 2 or (index + 1) % 10 == 0:
                print(f"{name} development trial {index}: {metrics['score']:.5f}", flush=True)
        best_four = sorted(trials[2:], key=lambda row: row["score"], reverse=True)[:4]
        finalists = [*trials[:2], *best_four]
        for trial in finalists:
            settings = settings_list[trial["trial"]]
            scores = [trial["score"]]
            for seed in SHORTLIST_SEEDS[1:]:
                metrics, _ = run(agent, settings, DEVELOPMENT, seed)
                scores.append(metrics["score"])
            trial["shortlist_score"] = float(np.mean(scores))
            trial["shortlist_seed_scores"] = json.dumps(scores)
        # Keep the incumbent as a control. The challenger can be the shared
        # version at incumbent settings or one of the four random finalists.
        winner = max(finalists[1:], key=lambda row: row["shortlist_score"])
        winners[name] = settings_list[winner["trial"]]
        rows.extend(trials)
        print(f"{name} locked trial {winner['trial']}: {winner['shortlist_score']:.5f}",
              flush=True)
    prefix = "phase2_visit" if visit_decay else "phase2_random"
    with Path(f"{prefix}_trials.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return winners


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--visit-decay", action="store_true",
                        help="Test learning rates that shrink with visits to each choice")
    visit_decay = parser.parse_args().visit_decay
    winners = tune(visit_decay)
    confirmation = range(430_000, 430_200) if visit_decay else CONFIRMATION
    prefix = "phase2_visit" if visit_decay else "phase2_random"
    candidates = {"Instructor baseline": (QLearningReferenceAgent, {})}
    for name, agent in AGENTS.items():
        candidates[f"Current {name}"] = (agent, CURRENT[name])
        candidates[f"Challenger {name}"] = (agent, winners[name])
    results, episode_scores = {}, {}
    for label, (agent, settings) in candidates.items():
        runs = [run(agent, settings, confirmation, seed) for seed in CONFIRMATION_SEEDS]
        summary = average([metrics for metrics, _ in runs])
        episode_scores[label] = np.array([scores for _, scores in runs])
        official, _ = evaluate(agent, settings)
        results[label] = dict(settings=settings, fresh=summary, official=official,
                              fresh_by_exploration_seed=[metrics for metrics, _ in runs])
        print(f"{label}: fresh {summary['score']:.5f}, official {official['score']:.5f}",
              flush=True)

    # Paired resampling of markets, after averaging over the fixed seed set.
    rng = np.random.default_rng(42)
    indices = rng.integers(len(confirmation), size=(10_000, len(confirmation)))
    comparisons = {}
    for name in AGENTS:
        for reference in (f"Current {name}", "Instructor baseline"):
            delta = episode_scores[f"Challenger {name}"] - episode_scores[reference]
            per_market = delta.mean(axis=0)
            interval = np.quantile(per_market[indices].mean(axis=1), [0.025, 0.975])
            comparisons[f"Challenger {name} minus {reference}"] = {
                "mean": float(delta.mean()), "market_ci95": interval.tolist(),
                "by_exploration_seed": delta.mean(axis=1).tolist(),
            }
    data = dict(confirmation_market_start=confirmation.start,
                confirmation_market_count=len(confirmation),
                confirmation_exploration_seeds=CONFIRMATION_SEEDS,
                results=results, comparisons=comparisons)
    Path(f"{prefix}_evaluation.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
