# WHOA

**Can't Be Done or Can't Do? Attributing Abstention in Decentralized Heterogeneous Multi-Agent Systems**

[Paper on arXiv (2612.10746)](https://arxiv.org/abs/2612.10746)

WHOA uses agent profiles to distinguish a task that the supplied evidence cannot resolve from a task that one agent cannot solve. Its Attributor updates the probability of task-level unanswerability from the observed stances and checks. For each unfinished task, its Router selects the agent and query with the greatest expected gain when that gain exceeds the asking cost λ. The code and frozen parameters are in [whoa](whoa/).

[![Figure 1(b). The running-cost dial cycles through the four-, six- and eight-agent WHOA teams against the frontier fitted to 116 baseline settings.](figures/readme/frontier.gif)](https://zgj19stat.github.io/whoa/)

[Drag the running-cost dial](https://zgj19stat.github.io/whoa/) to compare the three teams in Figure 1(b).

## Why attribution matters

The same “can't be done” reply can come from an agent that lacks the ability to answer or from a task that lacks the evidence. Figure 1(a) shows one of each.

<p align="center">
  <a href="figures/whoa_motivation.pdf"><img src="figures/readme/motivation.png" width="580" alt="Figure 1(a). Two agents report the same cause on an answerable and an unanswerable version of a MuSiQue task."></a>
</p>

## Main results

[![Figure 3. Over- and under-abstention, correct delivery and correct abstention, and average error against USD per 1,000 evaluation tasks for WHOA and eight baselines.](figures/readme/main_results.png)](figures/MuSiQue/exp_main_scatter.pdf)

Each entry is a percentage, with the sample standard deviation over five repeats in parentheses. Each baseline uses its lowest evaluation Err setting. WHOA uses λ = 0.02.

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

MM-AQA uses MAS-Itr with Claude Opus 5.5 as Verifier, up to three rounds and confidence threshold 0. CSC uses miscoverage α = 0.15 in the table. Its filled marker in Figure 3 is the prespecified α = 0.05. [All baseline settings (Figure B.4)](figures/MuSiQue/exp_baseline_settings.pdf)

### Team size and running cost

Table 2 compares three WHOA teams at λ = 0.02 on the same 1,500 evaluation pairs. Percentages are means over five repeats, with sample standard deviations in parentheses. Running cost uses the November 2026 Amazon Bedrock prices and excludes the grading judge.

| Agents | Err (%) | Acc (%) | PAcc (%) | USD per 1,000 tasks |
|---:|---:|---:|---:|---:|
| 4 | 15.51 (0.13) | 80.13 (0.13) | 61.92 (0.31) | 15.80 |
| 6 | 12.75 (0.47) | 83.47 (0.46) | 67.95 (0.66) | 35.76 |
| 8 | 10.43 (0.31) | 85.85 (0.33) | 72.51 (0.71) | 73.45 |

The four-agent team drops Claude Opus 5.5 and GPT-6.1 Sol from the six-agent team. The eight-agent team adds Claude Fable 5.2 and GPT-6.2 Astra. Over-abstention falls from 22.37% to 17.73% to 13.15% across the three teams.

### Profiling and threshold sensitivity

At λ = 0.02, WHOA's Err was 14.42%, 13.54%, 13.05% and 12.75% with 15, 30, 75 and 150 profiling pairs, respectively. The 75-pair setting differed from the full setting by 0.30% (paired 95% interval −0.05% to 0.60%).

On the profiling tasks, the largest reduction in Err and the largest increase in Acc across 357 threshold combinations were each 0.13% relative to the fixed thresholds (0.90, 0). Each combination uses 6,000 held-out stance replays. [Appendix B.4 reproduction details](docs/REPRODUCE.md#appendix-b4) · [Full threshold grid](results/threshold_grid.csv)

### Personas and online estimation

Six personas of one LLM do not replace six LLMs. With six personas of GPT-6.1 Sol, Err rises by 3.72% (paired 95% interval 2.76% to 4.51%). With six personas of Claude Opus 5.5, Err is also higher while the running cost is 1.7 times that of six LLMs. [Personas](whoa/personas.json)

Without profiling tasks, the online variant of WHOA estimates its parameters during deployment by the EM algorithm from feedback on whether each closed task is answerable. It reaches an Err of 13.69%, or 13.72% when this feedback stops after the first 300 tasks, and both settings outperform every baseline in Err, Acc and PAcc. Appendix B.5 also reports medium and weak feedback. [Estimator](whoa/online_em.py) · [Feedback levels](whoa/online_feedback.py) · [Reproduction details](docs/REPRODUCE.md#personas-and-online-estimation)

### One profile shared by the six agents

This experiment supplements version 2 of the paper. When Stage 1 fits a single profile for all six agents, Err rises by 1.16% (paired 95% interval 0.59% to 1.61%) and over-abstention by 2.41%, with 40% more tokens per task. [Setup, results and records](supplement/shared_profile/README.md)

## Reproduce the paper

Install Python, the packages below, and the `zstd` command. The numerical reproduction was tested with Python 3.9.1. From this checkout, run:

```sh
python3 -m pip install -r requirements.txt
python3 scripts/download_trajectories.py
python3 -B scripts/reproduce_all.py
```

The first script downloads the versioned records archives and verifies each file. The second runs offline and checks every numerical table of the paper, the text comparisons, the 116 baseline settings, WHOA across five asking costs and three team sizes, the two MAS of personas and the six online settings. The checked values, full-precision differences, and intervals are in [results/paper.json](results/paper.json). For dataset reconstruction, policy replay, and individual figures see [the reproduction guide](docs/REPRODUCE.md). The [release records](https://github.com/zgj19stat/whoa/releases/tag/v2.0.0) contain the decisions and token counts used in the paper.

## Data and attribution

MuSiQue-Audited comprises 150 profiling pairs and 1,500 evaluation pairs. Each pair has an answerable and an unanswerable version. Download the official MuSiQue-Full v1.0 files to reconstruct their text. The derived manifests retain their CC BY 4.0 attribution. [Data license and original authors](DATA_LICENSE.md)

The MIRT-Router baseline adapts the upstream MIRT model to the six agents in this experiment. The supplied rankings support offline reproduction. To obtain the upstream fitting dependencies, install `huggingface_hub`, `torch` and `transformers`, then run `python3 scripts/download_mirt.py --encoder` to fetch the upstream module and BERT encoder at fixed commits. See the [adapter](baselines/router_fit.py) and [fitted weights and rankings](baselines/irt_router). [Upstream IRT-Router](https://github.com/Mercidaiha/IRT-Router/tree/e8f258ced4ec3c40d795403603acd8c1cdfb994d)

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
