# Reproduction guide

Run commands from the repository root with Python assertions enabled. The numerical checks require NumPy and SciPy. Matplotlib and a TeX installation with pdfLaTeX, standalone, TikZ, Latin Modern, DejaVu Sans and sansmath are used to build the figure PDFs. Package versions in `requirements.txt` describe the verified replay environment.

## Install the records

```sh
python3 -m pip install -r requirements.txt
python3 scripts/download_trajectories.py
python3 -B records/runs/whoa/archive.py verify
python3 -B scripts/reproduce_all.py --output results/paper.json
python3 -B scripts/verify_exploratory_figures.py
```

An offline machine can use `python3 scripts/download_trajectories.py --from-dir /path/to/downloads` with the two records archives from the release. The installer verifies the compressed downloads against `MANIFEST.sha256` and each extracted member against `results/records_manifest.json`. The archive verifier checks every member digest, the five WHOA asking costs, and the 18 First Answer, All-Approve and Majority Vote settings against the figure data.

The keys of `results/paper.json` keep the table numbers of an earlier draft. `audit.table3`, `table4`, `table5`, `table6` and `sensitivity.table7` hold Tables B.1, B.2, B.3, B.6 and B.7 of the paper, and `appendix_b4_b5` holds Tables B.5 and B.9 with the related values in the text. The `group` field of each comparison uses the paper's numbering.

| Paper item | Source and reproduction |
|---|---|
| Table 1 | `scripts/reproduce_all.py` reduces the five repeat-level outcomes to means and sample SDs. PAcc requires both sides of a pair to succeed in the same repeat. |
| Table 2 and Appendix B.4 | The same command joins the four- and eight-agent decisions in `records/team_size/` to the six-agent trajectories by task and repeat. It computes Err, Acc, PAcc, sample standard deviations, running cost and paired Err intervals against six agents using 2,000 whole-family resamples. |
| Appendix B.1 and Table B.1 | The same command reconciles the two split manifests against `audit/screening.jsonl`, the first blind decisions and the replacement and follow-up receipts. |
| Table B.2 and Section 5 | The same command uses 2,000 resamples of whole question families, paired across methods and seeded with 20261129. Each reported contrast is baseline minus WHOA. The paired intervals in Table B.2 cover Err and Acc. |
| Table B.3 and Appendix B.4 | The command counts deployed actions at each asking cost, combines the observed call counts with metered usage by model and prices the calls in USD per 1,000 evaluation tasks. |
| Figure 1(a), Figure 2 | `python3 scripts/build_figures.py` compiles the two TikZ schematics. |
| Figure 1(b), Figures 3 and B.4 | The figure builder reads the 123 settings in `figures/MuSiQue/exp_main_points.csv`. The numerical command verifies terminal counts and USD coordinates for 116 baseline settings, five WHOA asking costs and two additional team sizes. Figure 1(b) joins the four-, six- and eight-agent WHOA teams at λ = 0.02. |
| Appendix B.2 and Figures B.1–B.3 | `scripts/reproduce_all.py` checks 21 reported estimates and bounds from the published comparison counts and archived interval endpoints, retaining raw values and differences. `scripts/verify_exploratory_figures.py` checks the Figure B.1 model totals and the point estimates and intervals drawn in Figures B.2 and B.3. `scripts/build_figures.py` renders the three figures. |
| Table B.6 and Appendix B.4 | The same command joins the three smaller profiling runs to the 150-pair reference by task and repeat, computes paired accuracy and running cost, and resamples question families for the 75-pair Err interval. |
| Table B.7 and Appendix B.4 | The same command derives all 12 displayed contrasts and the largest improvement from the 357 archived count rows. The full replay command below regenerates the grid from the profiling observations. |
| Table B.5 and Appendix B.4 | The same command scores the two MAS of personas in `records/personas/` against the six-agent trajectories by task and repeat. It computes running costs from `records/billing/ablation_usage.json` and paired Err and R_U intervals from 2,000 whole-family resamples. The abstention correlations and shared answers on the profiling tasks are archived values in `results/appendix_b4_b5.json`. |
| Table B.9 and Appendix B.5 | The same command scores the six online settings in `records/online/`, checks that they share one task stream per repeat and keep the agent asked first by WHOA, and reads the last re-estimated profiles from the per-wave parameters. The posterior medians and the estimator check on the first WHOA repeat are archived values in `results/appendix_b4_b5.json`. |
| Prompts B.1–B.7 | The prompts are in `whoa/prompts.json`. Prompt B.5 states the claim placeholder in words instead of the claim types T1–T3 of the file. |

The 371 replacement candidates in `audit/replacement_candidates.jsonl` are reconstructed from the frozen candidate order and the final manifests. The `retained` field records membership in the final dataset.

## Rebuild the tasks and replay decisions

Obtain `musique_full_v1.0_train.jsonl` and `musique_full_v1.0_dev.jsonl` from the [official data distribution](https://drive.google.com/file/d/1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h/view). The [pinned upstream repository](https://github.com/StonyBrookNLP/musique/tree/922ac98f19a201998dbdae6d7f2887a5258dbdeb) describes the file format.

```sh
python3 scripts/build_musique_audited.py /path/to/official/files
python3 -B scripts/verify_profiling.py
python3 -B scripts/replay_decisions.py --jobs 2
python3 -B scripts/build_figures.py
```

The first command verifies both official source hashes, seeks to 3,300 recorded offsets, and checks the four reconstructed model-input and scoring files byte for byte. The second checks the profiling response laws and reviewer estimates. The third reruns the Router, Attributor and the three fitted baselines against the recorded responses and blinded judgments. Reproduction makes zero model calls.

The public trajectories encode words appearing in the official task materials as indices into a vocabulary reconstructed locally from those materials. This preserves model replies, quotations and answer strings without bundling the official passages. The numeric results use the structural action and grading fields directly.

Appendix B.2 uses the counts and question-family interval endpoints in `results/appendix_b2.json`. Figures B.1–B.3 use the same comparisons. The [profiling prompts](../exploratory/prompts.json) and [board construction and question-family resampling code](../exploratory/comparisons.py) specify the three experiments.

## MM-AQA and CSC

The records archive supplies the recorded inputs to [both decision rules](../baselines/mmaqa_csc.py). The numerical command replays all 40 MM-AQA settings from the Reasoner confidence, Verifier decision and blinded candidate grade at each round. MAS-Seq uses one round. MAS-Itr also permits revisions. For CSC, the command calculates seven split-conformal thresholds from the 300 profiling scores, averages each candidate group's probability across three agents, and applies the singleton or consensus rule. Token counts are grouped by model and setting. Each setting covers 1,500 evaluation pairs over five repeats.

Table 1 selects the lowest-Err setting for each method. Figures 3 and B.4 mark all four MM-AQA configurations at confidence threshold 0 and CSC at α = 0.05. The CSC row in Tables 1 and B.2 uses α = 0.15. Appendix B.3 reports one-time profiling totals of about USD 16 for WHOA with 15 pairs and USD 43 for CSC with 150 pairs.

The experiments follow Madhusudhan, Yadav and Lacoste for MM-AQA and Wang et al. for CSC. The adapted prompts are in the baseline directories. [MM-AQA paper](https://arxiv.org/abs/2604.14799) · [CSC paper](https://doi.org/10.18653/2026.emnlp-main.830) · [MM-AQA prompts](../baselines/mmaqa/prompts.json) · [CSC prompts](../baselines/csc/prompts.json)

## Running cost

Apply the [November 2026 Bedrock prices](../baselines/rates.json) to uncached input, output, cache reads and cache writes, including the one-hour write rate where applicable. Include metered deployment usage and exclude calls to the grading judge. Scale the metered dollars by the ratio of all deployed calls to calls with recorded usage, then divide by the number of evaluation tasks and multiply by 1,000. For the two agents added in Table 2, Appendix B.4 specifies USD 8.80 per million input tokens and USD 44 per million output tokens. The five asking costs and baseline settings pool the evaluation repeats. The additional team sizes, profiling subsets, MAS of personas and online settings average the five repeat-level costs.

The grouped counts in `records/billing/model_usage.json` and, for Appendices B.4 and B.5, `records/billing/ablation_usage.json` supply the usage for this calculation. The five token counts per model follow the order above, with regular and one-hour cache writes stored separately. For the one-time profiling comparison, sum the corresponding charges directly. [Cost calculation](../scripts/running_cost.py)

## Appendix B.4

For the team-size comparison, Stage 1 uses the same 150 profiling pairs at each size. The asking cost is 0.02, the unanswerability threshold is 0.90, and the gain threshold is 0. In the four- and eight-agent records, `first` indexes the first agent queried. Indices 0–5 follow the model order in [the six-agent parameters](../whoa/parameters.json). The four-agent team uses indices 1, 2, 4 and 5. The eight-agent team adds Claude Fable 5.2 (6) and GPT-6.2 Astra (7), each of its eight agents receiving 375 first assignments per repeat.

The [subset manifest](../data/musique_audited/profiling_subsets.csv) gives the smallest nested subset containing each pair. Each subset has equal counts of two-, three- and four-hop pairs. The archive includes the fitted Stage 1 parameters and five evaluation repeats for each of 15, 30 and 75 pairs under `records/profiling_size/`. The main WHOA trajectories at λ = 0.02 supply the 150-pair row.

The threshold analysis holds each fold's Stage 1 estimates fixed, replays each of its held-out tasks 20 times and counts a referral to formal review as an abstention. Table B.7 subtracts the rates at (0.90, 0) from those at each displayed setting. To regenerate the [complete grid](../results/threshold_grid.csv) from the recorded stances and the [five fold profiles](../whoa/profiling_folds.json), run the following command after installing the records.

```sh
python3 -B scripts/replay_thresholds.py --jobs 2
```

## Personas and online estimation

Each MAS of personas runs six agents on GPT-6.1 Sol or on Claude Opus 5.5. The agent in slot i receives persona i of [the persona file](../whoa/personas.json), and every system prompt of that agent begins with the prefix given there. Stage 1 is rerun on the 150 profiling pairs for each MAS, and the frozen parameters are in `records/personas/<model>/parameters.json`. The rows of `records/personas/<model>/rNN.jsonl.gz` give the terminal action, the grade, the number of deployed calls, the slot of the agent asked first (`first`), the number of stances that answer (`takes`), the numbers of stances and abstentions (`stances`, `abstentions`), and whether the task went to a formal review (`reviewed`).

The online variant starts from the same parameters for every agent and re-estimates them after each wave of the stream. The [estimator](../whoa/online_em.py) implements the EM algorithm and the refits of the other Stage 1 coefficients, and [the feedback levels](../whoa/online_feedback.py) define strong, medium and weak feedback. The experiment recorded the medium level as `middle`. Each repeat orders the 3,000 evaluation tasks into one stream, with 12 waves of 50 tasks followed by 12 waves of 200 tasks. The settings ending in `_first_300` receive feedback on the first 300 tasks of the stream only. The rows of `records/online/<setting>/rNN.jsonl.gz` give the stream position, the wave, the outcome, the agent asked first and the fields `stances`, `abstentions` and `reviewed` of each task, and `rNN-parameters.jsonl.gz` gives the parameters re-estimated after each wave. The last wave, and in the settings ending in `_first_300` every wave after the first 300 tasks, is not followed by a re-estimation and records `null`. The deployment harness that collected these records is not part of the release.
