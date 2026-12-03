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

An offline machine can use `python3 scripts/download_trajectories.py --from-dir /path/to/downloads` with both archives from the release. The installer verifies the compressed downloads against `MANIFEST.sha256` and each extracted member against `results/records_manifest.json`. The archive verifier reconstructs the five-price summary and the 18 settings of First Answer, All-Approve and Majority Vote, checks request identities and ledger counts, and compares results against the scientific archive. The public receipts use the hashes of their public representations.

| Paper item | Source and reproduction |
|---|---|
| Table 1 | `scripts/reproduce_all.py` reduces the five repeat-level outcomes to means and sample SDs. PAcc requires both sides of a pair to succeed in the same repeat. |
| Appendix B.1 and Table 2 | The same command reconciles the two split manifests against `audit/screening.jsonl`, the first blind decisions and the replacement and follow-up receipts. |
| Table 3 and Section 5 | The same command uses 2,000 resamples of whole question families, paired across methods and seeded with 20261129. Each reported contrast is baseline minus WHOA. The paired intervals in Table 3 cover Err and Acc. |
| Table 4 and Appendix B.3 | The command counts deployed actions at each price and joins request IDs to usage receipts. Token cost includes input, cache reads, cache writes and output. The historical estimator scales the observed token total by total calls divided by calls with recorded usage. |
| Figure 1(a), Figure 2 | `python3 scripts/build_figures.py` compiles the two TikZ schematics. |
| Figure 1(b), Figures 3 and 7 | The figure builder reads the 73 settings in `figures/MuSiQue/exp_main_points.csv`. The numerical command verifies terminal counts, calls and token coordinates against trajectories for all 68 baseline settings and five prices. Figure 1(b) also includes the illustrative sweep from the manuscript drawing script. |
| Appendix B.2 and Figures 4–6 | `scripts/reproduce_all.py` checks 21 reported estimates and bounds from the published comparison counts and archived interval endpoints, retaining raw values and differences. `scripts/verify_exploratory_figures.py` checks the Figure 4 model totals and the point estimates and intervals drawn in Figures 5 and 6. `scripts/build_figures.py` renders the three figures. |

The 371 replacement candidates in `audit/replacement_candidates.jsonl` are reconstructed from the frozen candidate order and the final manifests. The `retained` field records membership in the final dataset.

## Rebuild the tasks and replay decisions

Obtain `musique_full_v1.0_train.jsonl` and `musique_full_v1.0_dev.jsonl` from the [official data distribution](https://drive.google.com/file/d/1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h/view). The [pinned upstream repository](https://github.com/StonyBrookNLP/musique/tree/922ac98f19a201998dbdae6d7f2887a5258dbdeb) describes the file format.

```sh
python3 scripts/build_musique_audited.py /path/to/official/files
python3 -B scripts/verify_profiling.py
python3 -B scripts/replay_decisions.py --jobs 2
python3 -B scripts/build_figures.py
```

The first command verifies both official source hashes, seeks to 3,300 recorded offsets, and checks the four reconstructed model-input and scoring files byte for byte. The second checks the profiling response laws and reviewer estimates. The third reruns the Router, Attributor and the three fitted baselines against the recorded responses and blinded judgments. SHA-256 references connect ledger entries to their actions. Reproduction makes zero model calls.

The public trajectories encode words appearing in the official task materials as indices into a vocabulary reconstructed locally from those materials. This preserves model replies, quotations and answer strings without bundling the official passages. The numeric results use the structural action and grading fields directly. The ledgers retain request and body hashes, visible response text, usage and status. Provider infrastructure identifiers and hidden reasoning are omitted.

Appendix B.2 uses the counts and question-family interval endpoints in `results/appendix_b2.json`. Figures 4–6 use the same comparisons.
