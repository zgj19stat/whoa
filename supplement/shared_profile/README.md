# One profile shared by the six agents

This experiment supplements version 2 of the paper and is not part of it. WHOA estimates one profile per agent. Here Stage 1 fits a single profile for all six agents, so Stage 2 no longer knows how the agent behind a stance tends to abstain. The agents, prompts, tasks, asking cost (λ = 0.02), thresholds (0.90, 0) and first answers are those of WHOA.

## Result

Sharing one profile raises Err by 1.16% (paired 95% interval 0.59% to 1.61%). The loss is on answerable materials: over-abstention rises by 2.41%, while wrong delivery on unanswerable materials does not change significantly. Each task takes 1.17 more calls and 40% more tokens.

| Profile | Err (%) | Acc (%) | PAcc (%) | R_A (%) | R_U (%) | Calls per task | Tokens per task | USD per 1,000 tasks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One per agent (WHOA) | 12.75 (0.47) | 83.47 (0.46) | 67.95 (0.66) | 17.73 (0.74) | 7.77 (0.29) | 2.46 | 11,190 | 35.76 |
| Shared by all agents | 13.91 (0.33) | 82.13 (0.48) | 65.35 (0.86) | 20.15 (0.44) | 7.68 (0.42) | 3.63 | 15,633 | 36.38 |

| Shared minus WHOA | Err | Acc | PAcc | R_A | R_U |
|---|---|---|---|---|---|
| Difference [95% interval] | +1.16 [0.59, 1.61] | −1.35 [−1.80, −0.67] | −2.60 [−3.57, −1.16] | +2.41 [1.35, 3.27] | −0.09 [−0.59, 0.35] |

Percentages are means over five repeats of 1,500 evaluation pairs, with sample standard deviations in parentheses. Intervals use 2,000 resamples of the task families. R_A is over-abstention on answerable materials, and R_U is wrong delivery on unanswerable materials.

## Why the shared profile loses

**It does not know whom to ask next.** Consider the 1,812 answerable task runs on which an agent other than Claude Opus 5.5 is asked first and abstains. WHOA always asks Claude Opus 5.5 next, because this agent rarely abstains on answerable materials, and the second agent answers in 56.5% of the runs. With a shared profile all remaining agents look the same. Claude Opus 5.5 is asked next in 20.3% of the runs, and the second agent answers in 31.5%. The net increase on these runs is 149 over-abstentions, out of 181 in total.

**It needs more evidence to conclude that a task can't be done.** With one profile per agent, two abstentions bring the posterior above 0.90 on every task that starts with two abstentions. With a shared profile, the posterior stays below 0.90 even after three abstentions, with a median of 0.894. The task then goes to a formal review, which usually confirms the missing evidence and moves the posterior just past the threshold. Formal reviews rise from 286 to 7,889 in 15,000 task runs.

## Setup

- **Stage 1.** The 150 profiling pairs and their recorded stances are those of WHOA. The parameters θ, τ, κ and ε are constrained equal over the agents and re-estimated by maximum likelihood. The regressions on cited evidence drop the agent intercepts, and the response laws of claim checks and the reviewer statistics pool the records of all agents. The recalibration of the posterior is refitted. The new stopping points required 450 new formal reviews.
- **Fit.** A likelihood-ratio test rejects a shared profile on the profiling observations (statistic 389.9, 30 constraints, p < 10⁻⁶³).
- **Ties.** Agents with the same profile have the same expected gain. The released policy resolves ties by agent index, which would always favor Claude Opus 5.5, so this setting draws a random agent order for each repeat and task.
- **Evaluation.** Five repeats of 3,000 tasks, paired with WHOA by task and repeat.

## Reproduce

From the repository root, install the release records and score this setting:

```sh
python3 scripts/download_trajectories.py
python3 -B supplement/shared_profile/evaluate.py
```

The script recomputes the tables, the intervals, the number of formal reviews and the counts of who is asked next, and compares them with [results.json](results.json).

| File | Content |
|---|---|
| [`whoa/shared_profile.py`](../../whoa/shared_profile.py) | Constrained fit, likelihood-ratio test and the policy with random ties |
| `parameters.json` | Frozen Stage 1 parameters |
| `records/rNN.jsonl.gz` | One row per task: terminal action, grade, deployed calls, whether it went to a formal review, and the stances in order (`history`: agent index and 0 = answers, 1 = can't be done, 2 = can't do) |
| `records/usage.json` | Token counts per model and repeat |

The row format follows the [persona records](../../docs/REPRODUCE.md#personas-and-online-estimation), and agent indices follow [the six-agent parameters](../../whoa/parameters.json). As for the other settings, the deployment harness is not part of the release.
