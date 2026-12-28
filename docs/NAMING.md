# Names used in the records

| Recorded name | Term in the paper or location |
|---|---|
| calibration, cal | Profiling tasks, under `data/musique_audited/profiling_*` and `records/profiling/` |
| eval | Evaluation tasks |
| family | Question family |
| team, member | MAS, agent |
| original | First Answer |
| verifier | All-Approve |
| vote | Majority Vote |
| irt_router | MIRT-Router |
| native, native_cost | MIRT-Router in the order of predicted performance, and with its cost setting |
| ears | EARS |
| mmaqa | MM-AQA |
| debate_csc | CSC |
| `ds_vote` | Weighted Vote |
| mark | The MAS abstains because the posterior reaches the threshold |
| withhold | The MAS withholds the answer after a formal review and abstains |
| no_candidate | No valid answer to deliver |
| technical | A call without a usable reply |
| T1, T2, T3 | A claim of a missing fact reviewed next to an answer, a step of an answer, and a claim of a missing fact on a task without an answer |
| O, N | A claim review by the author of the answer, and by another agent |
| low_cue, original_standard, low_cue_verifier | Weak prompt, standard prompt and same-model verifier of Figure B.1 |
| flagged, not_flagged | Result of the screening in Appendix B.1 |
| checker, skeptic, pragmatist, expert, quick, logician | The six personas of Table B.4, in `whoa/personas.json` |
| middle | Medium feedback, in `whoa/online_feedback.py` |
| Seq, Itr | MAS-Seq and MAS-Itr of MM-AQA on ProloNg |
| `m1_`, `m2_` | Profiling and evaluation pairs of ProloNg |

Random seeds and record keys keep their original spellings. In the names of settings, K is the largest number of agents that a baseline may ask, R the number of rounds, and t a threshold.
