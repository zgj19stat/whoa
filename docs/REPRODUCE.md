# Reproduction guide

Run the commands from the repository root with Python assertions enabled. The numerical checks require NumPy, SciPy and the `zstd` command. Matplotlib and a TeX installation with pdfLaTeX, standalone, TikZ, Latin Modern, DejaVu Sans and sansmath build the figures. No command makes a model call.

## Install the records

```sh
python3 -m pip install -r requirements.txt
python3 scripts/download_trajectories.py
python3 -B scripts/reproduce_all.py --output results/paper.json
python3 -B scripts/reproduce_prolong.py --output results/prolong.json
```

A machine without network access can use `python3 scripts/download_trajectories.py --from-dir /path/to/downloads` with the three archives of the release. The installer verifies the archives against `MANIFEST.sha256` and each extracted file against `results/records_manifest.json`.

`reproduce_all.py` covers MuSiQue-Audited and `reproduce_prolong.py` covers ProloNg. Both recompute the values from the records, compare them with the printed values and fail if a value differs by more than the rounding. In `results/paper.json`, keys such as `table_b2` follow the numbering of the paper, and `comparisons` lists every check with its table or section.

## MuSiQue-Audited

| Paper item | Source |
|---|---|
| Tables 1 and B.2 | `scripts/reproduce_all.py` reads the five repeats in `records/whoa/` and `records/comparison/`. The paired intervals use 2,000 resamples of question families. |
| Table 2 | The same command joins the runs with four and eight agents in `records/team_size/` to those with six agents by task and repeat. |
| Figures 1(a) and 2 | `scripts/build_figures.py` compiles the two TikZ sources in `figures/`. |
| Figures 1(b), 3 and B.4 | `scripts/build_figures.py` draws the settings in `figures/MuSiQue/exp_main_points.csv`. `scripts/reproduce_all.py` checks each point against the records. |
| Table B.1 | `scripts/reproduce_all.py` reconciles the manifests in `data/musique_audited/` with the audit decisions in `audit/`. |
| Appendix B.2, Figures B.1–B.3 | `scripts/reproduce_all.py` and `scripts/verify_exploratory_figures.py` check the printed estimates and the drawn points against the summary of counts and intervals in `results/appendix_b2.json`. The [prompts](../exploratory/prompts.json) and the [resampling code](../exploratory/comparisons.py) are included. |
| Table B.3 | `scripts/reproduce_all.py` counts the calls at each asking cost and prices them. |
| Table B.4 | `whoa/personas.json` |
| Table B.5 | `scripts/reproduce_all.py` scores the two MAS of personas in `records/personas/`. The correlations of abstentions and the shared answers on the profiling tasks are read from the summary in `results/appendix_b4.json`. |
| Table B.6 | The same command scores the runs with a shared profile in `records/shared_profile/`. |
| Table B.7 | The same command scores the runs with 15, 30 and 75 profiling pairs in `records/profiling_size/`. |
| Table B.8 | The same command reads the 357 combinations in `results/threshold_grid.csv`, which `scripts/replay_thresholds.py` regenerates. |
| Table B.9 | `whoa/online_feedback.py` |
| Table B.10 | `scripts/reproduce_all.py` scores the six online settings in `records/online/`. |
| Prompts B.1–B.7 | `whoa/prompts.json` |

### Rebuild the tasks and replay the decisions

Obtain `musique_full_v1.0_train.jsonl` and `musique_full_v1.0_dev.jsonl` from the [official data distribution](https://drive.google.com/file/d/1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h/view). The [upstream repository](https://github.com/StonyBrookNLP/musique/tree/922ac98f19a201998dbdae6d7f2887a5258dbdeb) describes the file format.

```sh
python3 scripts/build_musique_audited.py /path/to/official/files
python3 -B scripts/verify_profiling.py
python3 -B scripts/replay_decisions.py --jobs 2
python3 -B scripts/replay_thresholds.py --jobs 2
python3 -B records/runs/whoa/archive.py verify
```

The first command checks the hashes of the official files, reads the selected records and verifies the reconstructed inputs and scoring files byte for byte. The second fits the response laws of the claim reviews and the statistics of the formal reviewers again from the profiling records and compares them and the feature coefficients with the parameters of WHOA. The third replays the Router, the Attributor and the three fitted baselines on the recorded replies. The fourth regenerates the threshold grid. The last verifies the digests of the records and the counts of WHOA, First Answer, All-Approve and Majority Vote.

The records encode words of the official task materials as indices into a vocabulary that is rebuilt locally from these materials. This preserves replies, quotes and answers without redistributing the passages. The numerical results use the actions and grades directly.

### Records

- **Number of agents.** In `records/team_size/`, `first` is the index of the agent asked first. Indices 0 to 5 follow the order in [the parameters of WHOA](../whoa/parameters.json), 6 is Claude Fable 5.2 and 7 is GPT-6.2 Astra. The MAS of four agents uses indices 1, 2, 4 and 5.
- **Profiling pairs.** The [subset manifest](../data/musique_audited/profiling_subsets.csv) gives the smallest nested subset that contains each pair. Each folder of `records/profiling_size/` holds the Stage 1 parameters and the five repeats.
- **Personas.** The agent in slot i receives persona i of [the persona file](../whoa/personas.json). The rows of `records/personas/` give the final action, its grade, the number of calls, the slot asked first (`first`), the number of stances, abstentions and answers (`stances`, `abstentions`, `takes`) and whether the task went to a formal review (`reviewed`).
- **Shared profile.** The constrained fit and the tie-breaking are in [shared_profile.py](../whoa/shared_profile.py), and the parameters in [shared_parameters.json](../whoa/shared_parameters.json). The ratios of its formal reviews come from formal reviews at the stopping points of this variant. In `records/shared_profile/`, `history` lists the agent and the stance of each stance query in order, with 0 for an answer, 1 for “can't be done” and 2 for “can't do”.
- **Online variant.** The [estimator](../whoa/online_em.py) implements the EM algorithm and the refits, and [online_feedback.py](../whoa/online_feedback.py) defines the levels of feedback. The rows of `records/online/` add the position in the stream and the wave. Settings ending in `_first_300` receive feedback on the first 300 tasks only.
- **MM-AQA and CSC.** [mmaqa_csc.py](../baselines/mmaqa_csc.py) applies the two decision rules to the recorded confidence scores, Verifier decisions and probabilities. The adapted prompts are in [baselines/mmaqa](../baselines/mmaqa/prompts.json) and [baselines/csc](../baselines/csc/prompts.json).

## ProloNg

| Paper item | Source |
|---|---|
| Table 3, Tables C.2 and C.3 | `scripts/reproduce_prolong.py` reads WHOA from `records/prolong/whoa/0.01/` and applies the rules of [baselines.py](../prolong/baselines.py) to the replies in `records/prolong/baselines/`. The paired intervals use 10,000 resamples of pairs. |
| Table C.1 | The same command counts the rules and facts of the tasks in `records/prolong/tasks/`. |
| Table C.4 and Figure C.1 | The same command scores the baselines at every setting and checks each point of `figures/ProloNg/exp_prolong_points.csv`, which `scripts/build_figures.py` draws. |
| Table C.5 | The same command reads the independent stances in `records/prolong/baselines/stances/` and the Stage 1 parameters in `prolong/parameters.json`. |
| Table C.6 | The same command scores the five values of λ in `records/prolong/whoa/`. |
| Table C.7 | The same command scores the MAS of three and seven agents in `records/prolong/team_size/`. |
| Prompts C.1–C.6 | `prolong/prompts.json` |

### Replay the decisions

```sh
python3 -B scripts/replay_prolong.py --jobs 6
```

This command estimates the Stage 1 parameters again from the profiling records and replays all 50,000 runs of WHOA with five values of λ. The [Router and the Attributor](../prolong/policy.py) must choose the recorded query at every step.

### Generate the tasks

```sh
git clone https://github.com/halnegheimish/ProloNg
git -C ProloNg checkout f19c2d839e3d6351f6cc926b5d27073ad3e4553e
python3 -m pip install tqdm clingo
python3 -B -m prolong.tasks ProloNg/generate_programs.py --clingo
```

This command generates all 1,100 pairs from their seeds, compares them with the records byte for byte and checks both labels with our prover and with clingo. `--pairs N` limits it to N pairs of each file.

### Records

Agents are numbered in the order of `agents` in [parameters.json](../prolong/parameters.json). A task name ends in `P` for the answerable and `U` for the unanswerable task of its pair. Stances are 0 for an answer, 1 for “can't be done” and 2 for “can't do”. Charges (`usd`) are in US dollars. The path features of an answer (`features`) are the share of steps whose line is in the program, the number of steps divided by 20, whether each line leads to the next goal, and whether the last line is a fact.

- **`tasks/`** holds each program with its two queries, the missing fact, the depth and the seed.
- **`profiling/`** holds the profiling stances with the displayed numbers of “can't be done”, “can't do” and answer records (`shown`), the path features and the true status of each claim (`claim_status`), and the results of claim reviews and formal reviews.
- **`whoa/`** holds every query of every run in order, with the agent, its result, the path features and the charge, and the final action with its grade. `fact` is the fact that a “can't be done” names as missing, `claim` is the index of the claim that a claim review checks, `path` tells whether a forced answer gives a path, and `delivered` is the agent whose answer is delivered.
- **`team_size/`** holds the final action, its grade, the number of calls and the charge of each run with three and seven agents.
- **`baselines/stances/`** holds one independent stance of each agent on each task, which Majority Vote, MIRT-Router, EARS and Weighted Vote read. **`baselines/first_answer/`** holds the agents asked until the first answer and the votes of the other agents for All-Approve. **`baselines/mmaqa/`** holds the confidence, the grade and the Verifier decision at each round, with `null` for a grade when the Reasoner gives no answer and for a field that a reply lacks.

[grade.py](../prolong/grade.py) checks the paths of the answers. The ranking of MIRT-Router in [mirt_ranking.json](../prolong/mirt_ranking.json) comes from the MIRT model with the settings of [the adapter](../baselines/router_fit.py), trained on the profiling tasks of ProloNg with the query followed by the program as the input, cut to 512 tokens.

## Running cost

The running cost applies the [November 2026 prices of Amazon Bedrock](../baselines/rates.json) to uncached input, output, cache reads and cache writes. It includes all calls of the deployed agents and excludes those of the LLM judge. A call without a usage receipt is priced at the mean of the other calls of the same setting. The token counts of MuSiQue-Audited are in `records/billing/`, and the records of ProloNg give the charge of each call (`usd`). [Cost calculation](../scripts/running_cost.py)
