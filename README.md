# WHOA

**Can't Be Done or Can't Do? Attributing Abstention in Decentralized Heterogeneous Multi-Agent Systems**

WHOA uses agent profiles to distinguish a task that the supplied evidence cannot resolve from a task that one agent cannot solve. Its Attributor updates the probability of task-level unanswerability from the observed stances and checks. For each unfinished task, its Router selects the agent and query with the greatest expected gain when that gain exceeds the asking cost λ. The code and frozen parameters are in [whoa](whoa/).

[![Animated motivation schematic. As running cost rises, the baseline markers slide along the gray Pareto frontier. WHOA moves toward the origin, lowering both over-abstention and under-abstention.](figures/readme/frontier.gif)](https://zgj19stat.github.io/whoa/)

[Drag the running-cost dial](https://zgj19stat.github.io/whoa/) to explore the trade-off in Figure 1(b).

## Why attribution matters

The same “can't be done” reply can come from an agent that lacks the ability to answer or from a task that lacks the evidence. Figure 1(a) shows one of each.

<p align="center">
  <a href="figures/whoa_motivation.pdf"><img src="figures/readme/motivation.png" width="580" alt="Figure 1(a). Two agents report the same cause on an answerable and an unanswerable version of a MuSiQue task."></a>
</p>

## Main results

[![Figure 3. Over- and under-abstention, correct delivery and correct abstention, and average error against tokens per task for WHOA and six baselines.](figures/readme/main_results.png)](figures/MuSiQue/exp_main_scatter.pdf)

Each entry is a percentage, with the sample standard deviation over five repeats in parentheses. Each baseline uses its lowest evaluation Err setting. WHOA uses λ = 0.02.

| Method | Err | Acc | PAcc |
|---|---:|---:|---:|
| First Answer | 16.92 (0.54) | 78.16 (0.42) | 59.61 (0.61) |
| All-Approve | 17.69 (0.31) | 78.35 (0.16) | 59.11 (0.30) |
| Majority Vote | 16.95 (0.46) | 79.77 (0.33) | 60.93 (0.69) |
| MIRT-Router | 15.16 (0.17) | 81.17 (0.15) | 64.28 (0.34) |
| EARS | 15.16 (0.17) | 81.17 (0.15) | 64.28 (0.34) |
| Weighted Vote | 15.89 (0.39) | 80.54 (0.41) | 62.76 (0.79) |
| WHOA | **12.75 (0.47)** | **83.47 (0.46)** | **67.95 (0.66)** |

## Reproduce the paper

Install Python, the packages below, and the `zstd` command. The numerical reproduction was tested with Python 3.9.1. From this checkout, run:

```sh
python3 -m pip install -r requirements.txt
python3 scripts/download_trajectories.py
python3 -B scripts/reproduce_all.py
```

The first script downloads two versioned archives and verifies each file. The second runs offline and checks Tables 1–4, the text comparisons, and the 73 settings plotted in the main experiments. The checked values, full-precision differences, and intervals are in [results/paper.json](results/paper.json). For dataset reconstruction, policy replay, and individual figures see [the reproduction guide](docs/REPRODUCE.md). The [release assets](https://github.com/zgj19stat/whoa/releases/tag/v1.0.1) contain the trajectories and usage receipts.

## Data and attribution

MuSiQue-Audited comprises 150 profiling pairs and 1,500 evaluation pairs. Each pair has an answerable and an unanswerable version. Download the official MuSiQue-Full v1.0 files to reconstruct their text. The derived manifests retain their CC BY 4.0 attribution. [Data license and original authors](DATA_LICENSE.md)

The MIRT-Router baseline adapts the upstream MIRT model to the six agents in this experiment. The supplied rankings support offline reproduction. For optional refitting, `python3 scripts/download_mirt.py --encoder` downloads the upstream module and BERT encoder at fixed commits. See the [adapter](baselines/router_fit.py) and [fitted weights and rankings](baselines/irt_router). [Upstream IRT-Router](https://github.com/Mercidaiha/IRT-Router/tree/e8f258ced4ec3c40d795403603acd8c1cdfb994d)

## Citation

```bibtex
@article{zhu2026whoa,
  title = {Can't Be Done or Can't Do? Attributing Abstention in Decentralized Heterogeneous Multi-Agent Systems},
  author = {Zhu, Guojun and Chen, Xinyou and Zhang, Zhi and Zhou, Doudou},
  year = {2026}
}
```
