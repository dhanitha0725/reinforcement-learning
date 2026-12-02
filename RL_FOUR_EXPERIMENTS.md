# Four follow-up experiments

Fixed 20% exploration for SARSA was the strongest candidate. It increased the official local score from **0.04413 to 0.04920** and had a higher mean on two fresh comparisons. Both intervals for the gain include zero, and the decaying schedule scored better on the development markets. The committed SARSA remains the default, and the fixed schedule is a candidate for a side-by-side report figure.

## Results

The controls were the agents as committed on main. For each experiment, we chose the best challenger within its family on development markets, then compared that exact challenger with the control on separate markets. Phase 1 used 100 development and 300 fresh runs. Phase 2 used 60 development markets with three exploration seeds, then 200 fresh markets with five exploration seeds. The simulator and the score formulas were the same for all runs.

| Experiment | Best challenger from development | Fresh score, control → challenger | Fresh gain, 95% interval | Official seeds, control → challenger |
|---|---|---:|---:|---:|
| Phase 1 exploration decay | Epsilon-greedy, linear 5% → 1% | 1.26923 → 1.27933 | +0.01010 [−0.06973, +0.08950] | 1.31772 → 1.10392 |
| Phase 2 fixed exploration | Q-learning, 10% | 0.03474 → 0.03112 | −0.00362 [−0.00749, +0.00034] | 0.03821 → 0.03927 |
| Phase 2 fixed exploration | **SARSA, 20%** | **0.03309 → 0.03688** | +0.00379 [−0.00125, +0.00903] | **0.04413 → 0.04920** |
| Phase 2 training length | Q-learning, 450 episodes | 0.03474 → 0.03365 | −0.00109 [−0.00269, +0.00047] | 0.03821 → 0.04194* |
| Phase 2 training length | SARSA, 600 episodes | 0.03309 → 0.03487 | +0.00177 [−0.00027, +0.00394] | 0.04413 → 0.04701* |
| Phase 2 drawdown reward shaping | Q-learning, weight 0.50 | 0.03474 → 0.03339 | −0.00135 [−0.01095, +0.00808] | 0.03821 → 0.02985 |
| Phase 2 drawdown reward shaping | SARSA, weight 0.50 | 0.03309 → 0.03083 | −0.00226 [−0.01018, +0.00567] | 0.04413 → 0.03957 |

\* The longer runs used the official evaluation seeds with a different training budget. The official assignment scorer trains for 300 episodes, so these are separate diagnostic results. We rescaled the exploration schedule to match each run length.

The intervals resample matched market seed IDs. For Phase 2, the gains are first averaged over the chosen exploration seeds. The intervals describe market variation conditional on those training runs. In Phase 1 the random strategy consumes simulator randomness, so two agents sharing a seed ID can still encounter different price paths.

## Decision by experiment

1. **Keep Phase 1 at fixed 2% exploration.** The best decay schedule had a negligible fresh gain and a lower official local score. All tested decay schedules used the same 0.10 learning rate and initial arm warmup as the control.
2. **Treat fixed 20% SARSA as the leading challenger.** Fixed exploration stayed at 20% throughout training and exploration was disabled during evaluation. On the first fresh set it improved in four of five exploration-seed runs. A second check on 300 new markets and five new exploration seeds again favored it on average, **0.03256 → 0.03374**. The second gain was **+0.00118** with a 95% market interval of **−0.00147 to +0.00377**, and it improved in two of five runs. On the official test, return increased from 7.20% to 7.58% and drawdown fell from 5.57% to 5.32%. On both fresh comparisons it earned higher return with higher drawdown.
3. **Keep the official 300-episode budget.** We checked 150, 450, and 600 episodes. Longer training showed a small fresh gain for SARSA and a decline for Q-learning. The added training is useful for understanding the learning process outside the assignment budget.
4. **Keep the standard training reward.** The extra penalty charged the agent whenever its worst drawdown for the episode increased. On fresh markets it reduced both drawdown and return. Mean drawdown fell from 6.28% to 3.66% for Q-learning and from 5.92% to 3.63% for SARSA. The lost return outweighed the lower risk penalty in both scores.

## Reproduction

Run `python -B run_rl_followup_experiments.py` for the [initial experiment results](rl_followup_results.json) and `python -B run_rl_followup_experiments.py --confirm-sarsa` for the [SARSA replication](rl_followup_sarsa_replication.json). The initial file records every development candidate's metrics and the selected candidates' official and fresh metrics. Both runs are local.
