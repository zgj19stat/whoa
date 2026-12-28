# WHOA

**Can't Be Done or Can't Do? Attributing Abstention in Decentralized Heterogeneous Multi-Agent Systems**

[Paper on arXiv (2612.10746)](https://arxiv.org/abs/2612.10746) · [Interactive page](https://whoa-mas.github.io/) · [中文](https://whoa-mas.github.io/cn/)

[![WHOA in 28 seconds. Two agents leave opposite notes on one task. Swapping who wrote them moves the probability that the task can't be done from 54% to 89%. Over 10,000 runs on ProloNg, WHOA makes 24% fewer wrong calls than the best baseline.](figures/readme/whoa.gif)](https://whoa-mas.github.io/)

**[Play against WHOA](https://whoa-mas.github.io/)**: two real agents disagree on a real task. Guess who is right, then see who wrote which note.

When an agent of a multi-agent system (MAS) reports “can't be done”, either the task cannot be done or that agent cannot do it. WHOA tells the two apart by who abstained. Stage 1 estimates a profile of each agent on a few labeled profiling tasks. In Stage 2, the Attributor reads each abstention against the profile of its agent and updates the probability that the task is unanswerable, and the Router asks the agent and the query with the largest expected gain as long as this gain exceeds the asking cost λ. The method is in [whoa](whoa/), and its version for ProloNg is in [prolong](prolong/).

[![Figure 1(b). The running-cost dial cycles through WHOA with four, six and eight agents against the frontier fitted to 116 baseline settings.](figures/readme/frontier.gif)](https://zgj19stat.github.io/whoa/)

[Drag the running-cost dial](https://zgj19stat.github.io/whoa/) to compare WHOA with four, six and eight agents in Figure 1(b).

## Why attribution matters

The same “can't be done” can come from an agent that lacks the ability to answer or from a task that lacks the evidence. Figure 1(a) shows one of each.

<p align="center">
  <a href="figures/whoa_motivation.pdf"><img src="figures/readme/motivation.png" width="580" alt="Figure 1(a). Two agents report the same cause on an answerable and an unanswerable version of a MuSiQue task."></a>
</p>

## Main results

Both benchmarks consist of pairs of an answerable and an unanswerable task. Err averages the over-abstention rate on answerable tasks and the under-abstention rate on unanswerable tasks. Acc also requires delivered answers to be correct, and PAcc is the share of pairs whose two tasks are both handled correctly. Each entry is a percentage, with the standard deviation over five repeats in parentheses, and each baseline uses its setting with the lowest Err.

### MuSiQue-Audited

Multi-hop question answering with six agents, 150 profiling pairs and 1,500 evaluation pairs. WHOA uses λ = 0.02.

[![Figure 3. Over- and under-abstention, correct delivery and correct abstention, and average error against the running cost for WHOA and eight baselines on MuSiQue-Audited.](figures/readme/main_results.png)](figures/MuSiQue/exp_main_scatter.pdf)

| Method | Err | Acc | PAcc |
|---|---:|---:|---:|
| First Answer | 16.92 (0.54) | 78.16 (0.42) | 59.61 (0.61) |
| All-Approve | 17.69 (0.31) | 78.35 (0.16) | 59.11 (0.30) |
| Majority Vote | 16.95 (0.46) | 79.77 (0.33) | 60.93 (0.69) |
| MM-AQA | 19.40 (0.24) | 77.17 (0.48) | 55.55 (0.93) |
| CSC | 19.35 (0.08) | 76.95 (0.05) | 56.60 (0.16) |
| MIRT-Router | 15.16 (0.17) | 81.17 (0.15) | 64.28 (0.34) |
| EARS | 15.16 (0.17) | 81.17 (0.15) | 64.28 (0.34) |
| Weighted Vote | 15.89 (0.39) | 80.54 (0.41) | 62.76 (0.79) |
| WHOA | **12.75 (0.47)** | **83.47 (0.46)** | **67.95 (0.66)** |

Err keeps falling as the MAS grows. The running cost is in US dollars per 1,000 tasks at the Amazon Bedrock prices of November 2026.

| Agents | Err | Acc | PAcc | Running cost |
|---:|---:|---:|---:|---:|
| 4 | 15.51 (0.13) | 80.13 (0.13) | 61.92 (0.31) | 15.80 |
| 6 | 12.75 (0.47) | 83.47 (0.46) | 67.95 (0.66) | 35.76 |
| 8 | 10.43 (0.31) | 85.85 (0.33) | 72.51 (0.71) | 73.45 |

### ProloNg

Long deductions over Prolog programs of thousands of rules and facts, with five agents, 100 profiling pairs and 1,000 evaluation pairs. An answer gives one path of the proof, which code grades. WHOA uses λ = 0.01.

[![Figure C.1. Over- and under-abstention, correct delivery and correct abstention, and average error against the running cost for WHOA and seven baselines on ProloNg.](figures/readme/prolong_results.png)](figures/ProloNg/exp_prolong_scatter.pdf)

| Method | Err | Acc | PAcc |
|---|---:|---:|---:|
| First Answer | 39.12 (1.11) | 58.89 (0.99) | 31.66 (1.11) |
| All-Approve | 37.52 (1.46) | 61.32 (1.24) | 31.88 (2.04) |
| Majority Vote | 28.29 (0.82) | 69.69 (0.74) | 41.72 (1.27) |
| MM-AQA | 14.48 (0.53) | 85.03 (0.52) | 71.50 (0.93) |
| MIRT-Router | 16.58 (0.48) | 78.65 (0.97) | 62.52 (1.65) |
| EARS | 15.98 (0.60) | 79.19 (1.07) | 63.18 (1.81) |
| Weighted Vote | 15.00 (0.53) | 83.76 (0.58) | 70.42 (1.00) |
| WHOA | **10.98 (0.61)** | **88.06 (0.75)** | **78.28 (1.39)** |

| Agents | Err | Acc | PAcc | Running cost |
|---:|---:|---:|---:|---:|
| 3 | 20.97 (0.42) | 78.34 (0.36) | 61.52 (0.79) | 98 |
| 5 | 10.98 (0.61) | 88.06 (0.75) | 78.28 (1.39) | 363 |
| 7 | 2.03 (0.33) | 97.92 (0.32) | 95.88 (0.64) | 810 |

### Ablations and online estimation on MuSiQue-Audited

- **Who abstained.** When the six agents share one profile, Err rises by 1.16 points (paired 95% interval 0.59 to 1.61) and PAcc falls by 2.60 points. These losses are 48% and 71% of the lead of WHOA over the best baseline.
- **Different LLMs.** With six personas of GPT-6.1 Sol instead of six LLMs, Err rises by 3.72 points (2.76 to 4.51). Six personas of Claude Opus 5.5 need 1.7 times the running cost of six LLMs for about the same Err.
- **Few profiling tasks.** With only 15 profiling pairs, WHOA reaches an Err of 14.42% and outperforms every baseline in Err, Acc and PAcc.
- **No profiling tasks.** The online variant estimates its parameters during deployment from feedback on whether each closed task is answerable. It reaches an Err of 13.69%, or 13.72% when the feedback stops after the first 300 tasks.

## Reproduce the paper

Install Python, the packages below and the `zstd` command. From this checkout, run:

```sh
python3 -m pip install -r requirements.txt
python3 scripts/download_trajectories.py
python3 -B scripts/reproduce_all.py
python3 -B scripts/reproduce_prolong.py
```

The second command downloads the [records](https://github.com/zgj19stat/whoa/releases/tag/v3.0.0) and verifies each file. The last two run offline without model calls and take about a minute each. They recompute the numbers of the paper on MuSiQue-Audited and ProloNg from the records and compare them with the printed values. Their results are in [results/paper.json](results/paper.json) and [results/prolong.json](results/prolong.json). [The reproduction guide](docs/REPRODUCE.md) covers the individual tables and figures, the reconstruction of the tasks and the replay of the decisions.

## Data and attribution

MuSiQue-Audited is distributed as manifests that select, pair and audit records of MuSiQue. Download the official MuSiQue-Full v1.0 files to reconstruct the text. The ProloNg tasks are generated with the generator of ProloNg and are part of the records. [Data licenses and original authors](DATA_LICENSE.md)

MIRT-Router adapts the MIRT model of [IRT-Router](https://github.com/Mercidaiha/IRT-Router/tree/e8f258ced4ec3c40d795403603acd8c1cdfb994d) to the agents of each benchmark, and the [fitted weights and rankings](baselines/irt_router) are included. The [adapter](baselines/router_fit.py) needs `huggingface_hub`, `torch` and `transformers`, and `python3 scripts/download_mirt.py --encoder` fetches the upstream module and the BERT encoder at fixed commits.

## Citation

```bibtex
@misc{zhu2026whoa,
  title = {Can't Be Done or Can't Do? Attributing Abstention in Decentralized Heterogeneous Multi-Agent Systems},
  author = {Zhu, Guojun and Zhang, Zhi and Chen, Xinyou and Zhou, Doudou},
  year = {2026},
  eprint = {2612.10746},
  archivePrefix = {arXiv},
  primaryClass = {cs.MA}
}
```
