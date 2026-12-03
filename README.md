# RL Trading Arena

A coursework project that compares reinforcement learning agents in a synthetic trading market. Phase 1 chooses a weekly strategy with a multi-armed bandit. Phase 2 uses tabular Q-learning and SARSA to make daily trading decisions.

## Set up

Use Python 3.10 or later. From the project directory, install NumPy to run the agents and score them:

```powershell
python -m pip install numpy
```

Install the optional experiment dependencies to run the Gaussian-process search and redraw the figures:

```powershell
python -m pip install scipy matplotlib
```

The results were verified with Python 3.12.4, NumPy 2.1.3, SciPy 1.17.1, and Matplotlib 3.10.8.

## Reproduce the official simulator scores

```powershell
python -B eval_harness.py
python -B test_locally.py bandit_agent.py bandit
python -B test_locally.py ucb_bandit_agent.py bandit
python -B test_locally.py thompson_bandit_agent.py bandit
python -B test_locally.py q_learning_agent.py mdp
python -B test_locally.py sarsa_agent.py mdp
```

Phase 1 scores the mean cumulative reward over five 200-choice runs on seeds 7, 17, 27, 37, and 47. Phase 2 trains each agent on 300 episodes (seeds 0–299), then evaluates it on 50 held-out episodes (seeds 100000–100049). Its score is **mean return minus half of mean maximum drawdown**. The two scores measure different tasks.

### Phase 1 results

The fresh comparison uses the same 300 seeds for all five tuned configurations. A dash means the configuration has no recorded result on that exact set.

| Configuration | Settings | Official score | Fresh score |
|---|---|---:|---:|
| Random baseline | Uniform random strategy selection | 0.33750 | — |
| Baseline epsilon-greedy | Fixed 10% exploration, sample-average updates | 0.20705 | — |
| Initial tuned epsilon-greedy | Fixed 15% exploration, learning rate 0.20 | 1.10774 | 1.06257 |
| Sliding-window UCB | 50-choice window, exploration bonus coefficient 0.01 | 0.97594 | 1.09758 |
| Discounted Thompson sampling | Discount 0.94, observation noise 0.01, prior standard deviation 0.05 | 1.25991 | 1.00423 |
| Bayesian-tuned epsilon-greedy | Fixed 0.03118% exploration, learning rate 0.11435 (rounded) | 1.12631 | 1.20811 |
| **Wider-grid epsilon-greedy** | **Fixed 2% exploration, learning rate 0.10** | **1.31772** | **1.24881** |

The wider-grid agent had the highest observed mean on both sets. Testing exploration decay from 5% to 1% produced a small, uncertain gain on a separate fresh set, while its official score fell to 1.10392.

### Phase 2 results

All four tuned configurations below used 300 training episodes, a discount of 0.99, and an initial learning rate of 0.02 with a decay scale of 20 visits per state-action pair. The fresh column uses 200 markets and five training exploration seeds. Baseline Q-learning used a fixed learning rate of 0.10, a discount of 0.95, and 10% training exploration.

| Configuration | Training exploration or action rule | Official score | Fresh score |
|---|---|---:|---:|
| Random baseline | Uniform random actions | −0.04371 | — |
| Buy-and-hold baseline | Always go long | −0.03715 | — |
| Baseline Q-learning | Fixed 10% exploration | 0.02788 | — |
| Tuned Q-learning (default) | Linear decay from 50% to 10% | 0.03821 | 0.03474 |
| Tuned Q-learning | Fixed 10% exploration | 0.03927 | 0.03112 |
| Tuned SARSA (default) | Quadratic decay from 50% to 5% | 0.04413 | 0.03309 |
| Tuned SARSA | Fixed 20% exploration | **0.04920** | **0.03688** |

Both algorithms tried fixed rates of 5%, 10%, and 20% on the same development markets. The best fixed rate for each advanced to the fresh test. Fixed 20% SARSA had the highest official score among the evaluated 300-episode configurations. It also had a higher fresh mean than decaying SARSA on 200 markets and on a separate 300-market check (0.03374 versus 0.03256). Both uncertainty intervals for the gain include zero. The default SARSA configuration uses quadratic decay.

## Reproduce tuning and report figures

Run the commands from the project directory. Full sweeps take longer than a single evaluation and refresh their corresponding result files.

| Experiment | Command | Results |
|---|---|---|
| Initial tuning for both phases | `python -B tune_agents.py` | Prints the early development comparisons |
| Initial Phase 1 algorithm comparison | `python -B compare_bandits.py` | Prints the initial grids and separate per-seed comparison, also saved in [the original log](bandit_comparison_results.txt) |
| Wider Phase 1 grid and confirmation | `python -B verify_bandit_selection.py` | [48 grid trials](bandit_wider_grid_replay.csv) and [300-seed results](bandit_final_check.csv) |
| Phase 1 Gaussian-process search | `python -B optimize_bandit_gp.py` | [48 Bayesian optimization trials](bandit_gp_trials.csv) and [candidate evaluation](bandit_gp_evaluation.json) |
| Phase 2 full grid and matched-setting checks | `python -B optimize_phase2.py` | [Grid trials](phase2_grid_results.csv) and [evaluation results](phase2_evaluation.json) |
| Phase 2 random search and action sharing | `python -B improve_phase2.py` | [Random search trials](phase2_random_trials.csv) and [evaluation results](phase2_random_evaluation.json) |
| Phase 2 visit-based learning rate | `python -B improve_phase2.py --visit-decay` | [Visit-decay trials](phase2_visit_trials.csv) and [evaluation results](phase2_visit_evaluation.json) |
| Fixed versus decaying exploration, training length, and drawdown reward shaping | `python -B run_rl_followup_experiments.py` | [Configuration results and matched comparisons](rl_followup_results.json), including the official score for fixed 20% SARSA |
| Repeat the fixed 20% SARSA comparison | `python -B run_rl_followup_experiments.py --confirm-sarsa` | [Separate 300-market comparison](rl_followup_sarsa_replication.json) |
| Generate all four report figures | `python -B generate_report_figures.py` | PNG charts and their source CSVs in [report_figures](report_figures/) |
| Redraw only the SARSA exploration comparison | `python -B generate_report_figures.py --followup-only` | Uses the two saved experiment JSON files |

Trial scores from different development or fresh seed sets should be compared within their respective experiment. Training-length results for 150, 450, and 600 episodes are separate diagnostics because the official training budget is 300 episodes.
