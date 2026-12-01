"""Generate the report figures and their underlying local simulation data."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

import eval_harness as h
from bandit_agent import Agent as Bandit
from baseline_agents import EpsilonGreedyBanditAgent, QLearningReferenceAgent
from q_learning_agent import Agent as QLearning
from sarsa_agent import Agent as SARSA


OUT = Path(__file__).resolve().parent / "report_figures"
COLORS = ["#176b9c", "#b35322", "#626873"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def phase_one():
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    with (OUT / "phase1_rewards.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["agent", "market_seed", "pull", "arm", "reward", "cumulative_reward"])
        for color, (label, agent_class) in zip(COLORS, [
            ("Tuned epsilon-greedy", Bandit),
            ("Instructor epsilon-greedy", EpsilonGreedyBanditAgent),
        ]):
            h._pin_agent_randomness()
            histories = []
            for seed in h.BANDIT_EVAL_SEEDS:
                env = h.TradingBanditEnv(total_pulls=h.BANDIT_N_PULLS)
                agent = agent_class(env.n_arms)
                env.reset(seed=seed)
                cumulative = 0.0
                history = [cumulative]
                for pull in range(1, h.BANDIT_N_PULLS + 1):
                    arm = agent.select_arm()
                    reward = env.pull(arm)
                    agent.update(arm, reward)
                    cumulative += reward
                    history.append(cumulative)
                    writer.writerow([label, seed, pull, arm, reward, cumulative])
                histories.append(history)
            np.testing.assert_allclose(np.asarray(histories)[:, -1],
                                       h.run_bandit_eval(agent_class)["per_seed_rewards"])
            ax.plot(np.mean(histories, axis=0), color=color, lw=2.3, label=label)
    for start, end, label in [(0, 80, "Bull-heavy"), (80, 140, "Choppy-heavy"),
                              (140, 200, "Bear-heavy")]:
        if start == 80:
            ax.axvspan(start, end, color="#e8edf2", alpha=0.65, zorder=0)
        ax.text((start + end) / 2, 0.98, label, ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontsize=9)
    ax.margins(y=0.14)
    ax.set(xlim=(0, 200), xlabel="Weekly choices completed", ylabel="Mean cumulative reward",
           title="Phase 1 | Reward across the five official market seeds")
    ax.legend(loc="lower right")
    save(fig, "phase1_learning_curve")


def run_episode(env, agent, seed, training):
    state = env.reset(seed=seed)
    if training:
        agent.start_episode()
    done = False
    while not done:
        action = agent.act(state)
        next_state, reward, done, _ = env.step(action)
        if training:
            agent.update(state, action, reward, next_state, done)
        state = next_state
    realized = env.portfolio_value - 1
    drawdown = h._max_drawdown(env.episode_summary().portfolio_values)
    return realized, drawdown, realized - h.DRAWDOWN_PENALTY_LAMBDA * drawdown


def phase_two():
    train = range(h.MDP_TRAIN_SEED_START, h.MDP_TRAIN_SEED_START + h.MDP_N_TRAIN_EPISODES)
    held_out = range(h.MDP_EVAL_SEED_START, h.MDP_EVAL_SEED_START + h.MDP_N_EVAL_EPISODES)
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    comparison, panels = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    positions = np.arange(3)
    with (OUT / "phase2_episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["agent", "split", "episode", "market_seed", "return", "max_drawdown", "score"])
        for index, (label, cls) in enumerate([
            ("Q-learning", QLearning), ("SARSA", SARSA), ("Instructor baseline", QLearningReferenceAgent)
        ]):
            h._pin_agent_randomness()
            env = h.TradingEnv(episode_length=h.MDP_EPISODE_LENGTH)
            agent = cls(env.N_STATES, env.N_ACTIONS)
            metrics = {}
            for split, seeds in [("learning", train), ("training replay", train), ("held-out", held_out)]:
                if split != "learning":
                    agent.set_eval_mode(True)
                episodes = [run_episode(env, agent, seed, split == "learning") for seed in seeds]
                for episode, (seed, result) in enumerate(zip(seeds, episodes), 1):
                    writer.writerow([label, split, episode, seed, *result])
                metrics[split] = np.mean(episodes, axis=0)
                if split == "learning":
                    rolling = np.convolve(np.asarray(episodes)[:, 0], np.ones(20) / 20, mode="valid")
                    ax.plot(np.arange(20, len(train) + 1), rolling, lw=2,
                            color=COLORS[index], label=label)
            official = h.run_mdp_eval(cls)
            np.testing.assert_allclose(metrics["held-out"],
                                       [official[key] for key in ("mean_return", "mean_max_drawdown", "score")])
            for col, panel in enumerate(panels):
                offset = positions[index]
                panel.bar(offset - 0.18, metrics["training replay"][col], 0.34,
                          color="#6b879b", label="Training replay (300)")
                panel.bar(offset + 0.18, metrics["held-out"][col], 0.34,
                          color="#3c6355", label="Held-out (50)")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlabel="Training episode", ylabel="Mean episode return (last 20)",
           title="Phase 2 | Return while the agents learn")
    ax.legend()
    save(fig, "phase2_learning_curve")
    for panel, title in zip(panels, ["Mean return", "Mean maximum drawdown", "Mean score"]):
        panel.set_title(title)
        panel.set_xticks(positions, ["Q-learning", "SARSA", "Baseline"], fontsize=8)
        panel.axhline(0, color="#555555", lw=0.8)
    for panel in panels[:2]:
        panel.yaxis.set_major_formatter(PercentFormatter(1))
    handles, labels = panels[0].get_legend_handles_labels()
    comparison.legend(handles[:2], labels[:2], loc="outside lower center", ncol=2)
    comparison.suptitle("Phase 2 | Final policies on training and held-out markets")
    save(comparison, "phase2_training_vs_heldout")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.18, "axes.axisbelow": True})
    phase_one()
    phase_two()
    print(f"Generated three figures and two CSV files in {OUT}. Official-score parity checks passed.")
