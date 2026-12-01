# Phase 2 follow-up experiments

Both agents now reduce their learning rate as they practice a specific state and action. The initial rate remains 0.02. After 20 previous updates to the same table entry, its rate is 0.02 divided by the square root of 2. This lets early observations move the estimate more and later observations move it less. The chosen version uses three action values per state.

## What we tested

- **Action sharing at the previous settings.** The simulator treats hold as flat when the agent is in cash and as long when invested. We tested one table entry per resulting position. Across four exploration seeds on the development markets, Q-learning fell from 0.04207 to 0.04054 and SARSA fell from 0.04454 to 0.03642. Sharing also changes the distribution of random choices, so these results cover the combined effect of sharing values and exploring the two positions uniformly.
- **Random search.** Both algorithms tried the same 20 randomly sampled settings, each with and without shared actions, for 40 configurations per algorithm. The initial learning rate ranged from 0.003 to 0.10 on a log scale. The discount ranged from 0.90 to 0.999, with more samples near 1. Starting exploration ranged from 0.10 to 0.80, and ending exploration ranged from 0 to 0.20 without exceeding the starting value. Schedules were linear or quadratic. We retrained the four best sampled settings and the two controls with three extra exploration seeds on the same 40 development markets. The selected challengers raised the official local scores to 0.04287 for Q-learning and 0.04080 for SARSA. On 200 fresh markets, their averages fell from 0.01769 to 0.01641 and from 0.01578 to 0.01551, respectively.
- **Learning rate by visit count.** We kept each agent's previous discount and exploration schedule. We tried initial rates of 0.02, 0.05, and 0.10 with decay scales of 20, 100, or 400 visits. We repeated the top four remaining configurations, the previous version, and the 0.02/20-visit configuration across four exploration seeds on the development markets. The same setting won for both algorithms, with an initial rate of 0.02 and a decay scale of 20 visits.

## Final results

The fresh test for visit-based learning used markets 430000–430199 and five exploration seeds. Each training run used the assignment's same 300 training markets. The official local test scored 50 markets with the starter harness's fixed exploration seed.

| Agent | Fresh score | Official local score | Official return | Official max drawdown |
|---|---:|---:|---:|---:|
| Instructor baseline | 0.00533 | 0.02788 | 4.42% | 3.26% |
| Previous Q-learning | 0.01669 | 0.03341 | 4.98% | 3.28% |
| Q-learning with visit decay | **0.01782** | **0.03821** | 6.82% | 5.99% |
| Previous SARSA | 0.01783 | 0.03626 | 5.43% | 3.61% |
| SARSA with visit decay | **0.01855** | **0.04413** | 7.20% | 5.57% |

The visit-based versions spent more days invested on fresh markets. Q-learning went from 36.0% to 49.1% and SARSA went from 41.5% to 50.6%. Both gained more on average and had larger drawdowns. The increase in return outweighed the larger risk penalty on average.

The fresh-score gains versus the previous versions were +0.00112 for Q-learning and +0.00072 for SARSA. The 95% paired bootstrap intervals over markets were −0.00423 to +0.00656 and −0.00362 to +0.00503, respectively. The new versions improved on only two of five and one of five exploration seeds, respectively. The bootstrap intervals condition on the five runs and do not measure variability across training markets. SARSA is the recommended local candidate based on these averages and its official score, with limited evidence that the improvement would repeat.

## Reproduction and logs

```powershell
python -B improve_phase2.py
python -B improve_phase2.py --visit-decay
python -B test_locally.py q_learning_agent.py mdp
python -B test_locally.py sarsa_agent.py mdp
```

The [random-search trials](phase2_random_trials.csv), [random-search evaluation](phase2_random_evaluation.json), [visit-decay trials](phase2_visit_trials.csv), and [visit-decay evaluation](phase2_visit_evaluation.json) contain settings and scores. The [earlier grid results](PHASE2_OPTIMIZATION.md) document the previous versions. All tests were local.
