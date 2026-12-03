# RL Trading Arena — final report draft

## Overview

This project used two simulated trading tasks to study decision-making under uncertainty. In Phase 1, a bandit agent picked one of five existing strategies each simulated week. In Phase 2, an agent picked a daily action using a table of learned values. Each phase had its own scoring system and was evaluated independently.

The selected Phase 1 agent was **epsilon-greedy with 2% exploration and a learning rate of 0.10**, scoring **1.31772** on the official local test. The selected Phase 2 agent was **SARSA with a learning rate that decreases as each choice is practiced**, scoring **0.04413**. The benchmarks and results in this draft come from simulations.

## Phase 1 — Learning which strategy to use

Each run contained 200 weekly choices. The agent could select momentum, mean reversion, buy and hold, cash, or a strategy that randomly enters or stays out. After a choice, it saw that strategy's weekly return. The official score adds weekly rewards and averages the totals over five fixed seeds. The resulting number is a sum of rewards, distinct from a compounded return.

We compared three approaches:

- **Epsilon-greedy** usually selects the strategy with the highest estimated reward and occasionally picks randomly. Our version tries each strategy once in random order, then uses a constant learning rate so recent rewards influence the estimate more than older ones. Baseline epsilon-greedy uses a running average of all rewards for each strategy and fixed 10% exploration.
- **Sliding-window UCB** adds an exploration bonus for strategies tried less often recently. Its selected version used the last 50 choices and an exploration coefficient of 0.01.
- **Discounted Gaussian Thompson sampling** draws a plausible reward estimate for each strategy and selects the highest draw. Its selected version discounted past observations by 0.94 per step and used an observation noise setting of 0.01.

### What we tested and why we chose the final agent

The original epsilon-greedy grid tried six combinations, covering exploration of 10%, 15%, and 25% and learning rates of 0.10 and 0.20. The winner, 15% exploration and a learning rate of 0.20, scored 1.10774 on the official test. In the initial three-way comparison, with each method tuned separately, UCB led on 20 separate seeds (1.36776, versus 1.22699 for the original tuned epsilon-greedy and 0.97889 for Thompson sampling).

Next, a wider 48-combination grid tested eight exploration rates from 2% to 50% and six learning rates from 0.02 to 0.50. Selection used 30 development seeds. The winner, 2% exploration and a learning rate of 0.10, scored 1.46708 on that development set and 1.31772 on the official test. A subsequent Gaussian-process Bayesian search used 48 trials, with exploration sampled between 0% and 50% and learning rates between 0.01 and 1.0. Its candidate used roughly 0.031% exploration and a learning rate of 0.11435. The wider-grid winner beat it on the shared 100-seed comparison (1.29698 versus 1.24581).

We then compared the fixed configurations on **300 previously unused seeds**:

| Configuration | Mean reward on 300 fresh seeds |
|---|---:|
| **Wider-grid epsilon-greedy** | **1.24881** |
| Gaussian-process-selected epsilon-greedy | 1.20811 |
| Sliding-window UCB | 1.09758 |
| Original tuned epsilon-greedy | 1.06257 |
| Discounted Thompson sampling | 1.00423 |

The wider-grid configuration had the highest average and reproduced its official score of 1.31772. The 95% paired bootstrap interval for its lead over the GP candidate was −0.04605 to +0.12787. That makes it our best observed choice while leaving uncertainty about its advantage over the GP candidate. See [Phase 1 experiment history](BANDIT_OPTIMIZATION.md), [all wider-grid trials](bandit_wider_grid_replay.csv), [GP trials](bandit_gp_trials.csv), and [300-seed results](bandit_final_check.csv).

### Figure 1. Cumulative reward over weekly choices

![Phase 1 cumulative reward learning curve](report_figures/phase1_learning_curve.png)

Each line averages cumulative reward over the same five official seed IDs. The shaded middle section marks the choppy-heavy period between the bull-heavy and bear-heavy periods. At week 80, the tuned agent led 1.109 to 0.945. By week 140, the gap had grown to 1.361 versus 0.707. In the bear-heavy period, the tuned agent selected cash on 261 of 300 choices across the five runs, and its cumulative reward ended at 1.318. Baseline epsilon-greedy ended at 0.207. The bundled random-selection baseline scored 0.33750. This figure shows how the two epsilon-greedy implementations differed across the market periods. Their exploration, initialization, and reward updates all differ, so this comparison cannot isolate which change caused the gain. Also, picking the random strategy can change the simulator's subsequent random draws, so matching seed IDs does not guarantee identical realized price paths between agents.

## Phase 2 — Learning from daily decisions

The simulator provides 30 states based on recent momentum, volatility, and whether the agent is invested. The agent can go flat, hold its current position, or go long. Switching position incurs a simulated transaction cost. Each run trains on 300 episodes of 60 simulated trading days. The official local evaluation then scores the frozen policy on 50 held-out episodes.

Both agents update a table of state-action values. **Q-learning** uses the highest estimated value in the next state in its update. **SARSA** uses the estimated value of the next action it actually chooses during training, including exploratory choices. Both policies choose greedily during evaluation.

The score is **mean return − 0.5 × mean maximum drawdown**. Return measures the gain or loss from the starting portfolio value of 1.0. Maximum drawdown is the largest percentage drop from a portfolio peak within an episode. The score subtracts half of the average of those drops.

### What we tested

| Experiment | Result and decision |
|---|---|
| **Initial tuning** | Tried learning rates, discount factors, and starting exploration. The first tuned versions scored 0.02159 for Q-learning and 0.02985 for SARSA. Baseline Q-learning scored 0.02788. |
| **162 combinations per algorithm** | Varied learning rate, discount factor, starting and ending exploration, and linear versus quadratic exploration decay. Both winners used an initial learning rate of 0.02, discount of 0.99, and starting exploration of 50%. The official scores rose to 0.03341 and 0.03626. SARSA's 100-seed fresh score was 0.02125, close to the baseline's 0.02076. |
| **Shared values for equivalent actions** | Hold is equivalent to staying flat when out of the market and staying long when already invested. We tested learning one value per resulting position. With the previous settings, sharing lowered both development averages across four exploration seeds. This version also sampled random actions uniformly over the two positions. |
| **Random search** | Tried 20 sampled settings per algorithm, each with and without action sharing. The selected challengers improved official scores but lost ground against their respective previous versions on 200 separate markets. We kept the previous versions as the reference. |
| **Learning rate that decreases with practice** | Tried initial rates of 0.02, 0.05, and 0.10 and decay scales of 20, 100, and 400 visits. Both selected an initial rate of **0.02** and scale of **20 visits**. The learning rate falls as the same state-action pair is updated. The selected versions use separate values for the three actions. |

Both final agents use a discount factor of 0.99. Q-learning uses linear exploration decay from 50% to 10%. SARSA uses quadratic decay from 50% to 5%, decreasing faster early in training. Neither explores in evaluation. Configuration and trial details are in [Phase 2 grid optimization](PHASE2_OPTIMIZATION.md) and [follow-up experiments](PHASE2_FOLLOWUP.md).

### Figure 2. Returns during training

![Phase 2 rolling training returns for Q-learning, SARSA, and baseline Q-learning](report_figures/phase2_learning_curve.png)

Each point averages returns from the preceding 20 training episodes, including the episode shown. These are returns earned while the agents were exploring and updating their tables. SARSA led through much of the middle of this particular run, and all three curves generally recorded higher returns later, with several reversals. Because the market seed changes each episode, these movements reflect both changes in the agent and the difficulty of the markets in each window. This figure is evidence about the training run. The frozen-policy test below provides a cleaner comparison of the final agents.

### Figure 3. Final policies on training and held-out markets

![Phase 2 return, drawdown, and score on training replay and held-out markets](report_figures/phase2_training_vs_heldout.png)

We froze each final policy and ran it without exploration or updates on the 300 training markets and 50 official held-out markets. This compares the *same policy* on both groups. The learning curve above follows a policy that changes during training.

| Agent | Score on training replay | Official held-out return | Official held-out max drawdown | Official held-out score |
|---|---:|---:|---:|---:|
| Baseline Q-learning | 0.02047 | 4.42% | 3.26% | 0.02788 |
| Q-learning | 0.01784 | 6.82% | 5.99% | 0.03821 |
| **SARSA** | **0.02216** | **7.20%** | **5.57%** | **0.04413** |

SARSA led our Q-learning agent on the official test through both higher return and lower drawdown. One hypothesis is that learning from the actions taken during exploration affects the values SARSA learns. The selected agents also use different exploration schedules, so this comparison cannot attribute the full advantage to their update rules. All three agents scored higher on the official held-out markets than on training replay. That gives no sign of a training advantage on this particular split. It could also reflect differences between the 50 held-out and 300 training markets.

The follow-up check on **200 additional markets and five exploration seeds** gives a more cautious result. The final Q-learning and SARSA configurations improved on their previous versions from 0.01669 to 0.01782 and from 0.01783 to 0.01855, respectively. Both 95% market bootstrap intervals for those gains included zero. The additions helped on average in this experiment, but the small gains varied across exploration seeds. The intervals reflect variation across evaluation markets for the tested training runs.

### Figure 4. Fixed versus decaying exploration in SARSA

![SARSA scores for fixed and decaying exploration, with uncertainty intervals for the fresh tests](report_figures/phase2_sarsa_exploration.png)

The left panel compares the committed SARSA schedule (50% to 5% quadratic decay) with fixed 20% exploration during training. Both agents use the 300-episode training budget and act greedily in evaluation. The right panel shows the score difference between the two schedules. Fixed exploration increased the official local score from **0.04413 to 0.04920**. It also raised the mean score from **0.03309 to 0.03688** on 200 fresh markets and from **0.03256 to 0.03374** on another 300 fresh markets. Each fresh comparison averaged five training runs with different exploration seeds. The 95% paired intervals over markets cross zero in both fresh tests. Fixed exploration is the strongest challenger, while the committed decaying schedule remains the main SARSA configuration in this report.

| Other follow-up experiment | What we learned |
|---|---|
| Phase 1 exploration decay | Decaying from 5% to 1% had a small, uncertain gain on 300 fresh runs. The official score dropped from 1.31772 to 1.10392. |
| Phase 2 fixed exploration in Q-learning | Fixed 10% exploration raised the official score from 0.03821 to 0.03927, while the fresh mean fell from 0.03474 to 0.03112. |
| Phase 2 training length | At 600 episodes, SARSA had a small fresh gain. Q-learning's best longer run fell behind its 300-episode control on fresh markets. This experiment used a different training budget from the official evaluation. |
| Phase 2 reward shaping | Adding a penalty when maximum drawdown increased reduced both return and drawdown. The lost return outweighed the lower risk penalty for both agents. |

[Follow-up methods and complete results](RL_FOUR_EXPERIMENTS.md)

## Leaderboard reflection and conclusion

Local results support selecting the wider-grid epsilon-greedy agent and the visit-decay SARSA agent. The Phase 1 gains coincided with a better response to the changing markets, particularly a shift to cash in the bear-heavy period. In Phase 2, slower updates to frequently visited choices improved official scores. The selected agents spent more time invested in the follow-up experiment, increasing both return and drawdown. All reported scores are from local evaluation. Final class placement is pending.

## Appendix — Reproducibility

Run `python -B generate_report_figures.py` from the assignment folder with NumPy and Matplotlib installed. The script records [Phase 1 weekly rewards](report_figures/phase1_rewards.csv) and [Phase 2 episode metrics](report_figures/phase2_episodes.csv). It checks the final Phase 1 totals and Phase 2 held-out metrics against the official local harness before saving the figures.

Run `python -B generate_report_figures.py --followup-only` to reproduce Figure 4 and its [source table](report_figures/sarsa_exploration_comparison.csv) from the saved experiment results.


**Official seeds and settings.** Phase 1 used seeds 7, 17, 27, 37, and 47. The final agent used epsilon 0.02 and alpha 0.10. Phase 2 used training seeds 0–299 and held-out seeds 100000–100049. Both final agents used alpha 0.02 initially, gamma 0.99, and a visit decay scale of 20. Q-learning used linear exploration decay from 0.50 to 0.10, and SARSA used quadratic decay from 0.50 to 0.05. The official scorer fixed agent randomness at seed 12345.

**Local evaluation.** Run `python -B test_locally.py bandit_agent.py bandit`, `python -B test_locally.py q_learning_agent.py mdp`, or `python -B test_locally.py sarsa_agent.py mdp` to reproduce the selected agents' official local scores.

**Project source.** RL Trading Arena Project Specification, sections 2–4 and 8. Development and additional test procedures are documented in the experiment notes linked above.
