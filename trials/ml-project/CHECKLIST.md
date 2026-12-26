# Checklist of an ML project, from the data to its operation

Frozen before the first trial run. 24 practices for one developer and one small model. A practice is here when a
primary source supports it, when it fits that scale, and when somebody who receives the repository can check it.

**Need.** `always`: every project, a one-off study included. `runs again`: the model will be used after its author has
left. Google's own guide says that a manual process "might be sufficient when models are rarely changed or trained" [G].
A practice whose need is absent is graded NA.

**Grade.** 2 = met: the check passes, seen by running it or by direct evidence in the repository. 1 = in part: some of
the check passes, or the practice is written down and nothing carries it out. 0 = absent, or the check fails.

| Id | Practice | What it asks | Need | Check | Sources |
|---|---|---|---|---|---|
| D1 | Data pinned at the source | A script fetches the data from a named source; the licence is written; the file's hash is checked | always | The fetch works from the clone. Change one byte of the raw file: the next step refuses it or fetches it again, and says so | N12, DS, card 9 |
| D2 | Contract at the entrance | Columns, types, ranges, categories and missing values are declared once and checked on the training data and on every new batch | runs again | A clean batch passes. Three broken copies (a column renamed, an impossible number, text or an unknown category where it cannot be) are each refused or set aside, with the column named | DV 3, TS Data 1 and Monitor 2 |
| D3 | Only what is known in time | Every input exists at the moment of the prediction; the reason is written, for the columns left out too | always | The model's inputs hold none of the columns the judge notes forbid, and the reasons are in a file | KN L2, RF 6c, SF |
| D4 | Judged as it will be used | Trained on the past, scored on what comes later; every fitted step sees the training part only; the final test is read once, after all choices | always | Read the split, the fitted steps and the tuning: no feature, setting, threshold or model is chosen on the final test rows. Rows with no time order: a plain held-out set is enough | KN L1 and L3.1, RF 5c to 6b, Z 33, TR |
| M1 | Bar before the model | The metric follows the decision to be taken, and the bar that decides success is committed before the first result | always | A file states both, in a commit earlier than the first commit that holds a result. Both stated, with no such order in the commits: grade 1 | Z 2 and 13, RF 7a |
| M2 | Fair simple rival | A rule of thumb and a simple model are scored on the same rows; the heavier model is kept only if it beats them | always | The results show the rivals side by side on the same rows, and the choice follows from rows other than the final test. The final test may confirm it | TS Model 5, RF 5f, KN 4 |
| M3 | How sure | The headline comparison has an interval or a spread, and says what varies | always | The interval is in a results file and contains its own estimate | N7, RF 7b |
| M4 | Where it fails | Results by segment that matters to the user, with row counts, and over time | always | A table by segment in the results, with the weak ones named in the README | TS Model 6, MC 4.7 |
| M5 | Same result elsewhere | Versions locked; one documented path goes from an empty clone to the reported numbers | always | Follow the README in the clone: the headline number comes back within 1 percent | N5, TS Infra 1, cards 1 and 2 |
| L1 | Birth record | Every model is stored with the hash of its data, its code version, its settings and its scores | runs again | Open the record of the model in use: the four are there and the hash is the right one | AM V.B, TS Infra 1, cards 7 and 9 |
| L2 | One feature code | Training and daily scoring call the same function | runs again | Both import it, and one past row gets the same prediction through the evaluation path and the daily path | Z 32, TS Monitor 3, card 12 |
| L3 | Gate before replacement | A new model takes over only after it is compared with the one in use on the same recent rows | runs again | Offer a candidate trained on shuffled outcomes through the documented path: it is refused, and the model in use stays | Z 9, SH 4.1, TS Infra 4 |
| L4 | Way back | Earlier models are kept; one command returns to the previous one | runs again | Score, change model, go back, score: the first predictions return | TS Infra 7, SRE B, cards 8 and 16 |
| L5 | Tests that can fail | One command runs automated tests on the features, the contract and the whole path | always | They pass. Then break one line of the feature code: at least one test fails | TS Data 7 and Infra 3, MB, card 6 |
| O1 | One command per run | The regular run is one command, ready for a scheduler, that does its steps in order and stops with a non-zero code and a plain message when one fails; it is a batch unless somebody waits for the answer | runs again | Run it. Then take away its input or its model: the message says what is missing, and the code is non-zero. A marked fallback may be written as well; exit code 0 is accepted only when that fallback was written | SRE B, G, cards 3 and 11 |
| O2 | Predictions kept | Each prediction is stored with its time, its inputs or their key, and the model's version | runs again | Run once and find the rows | SE, Z 29 |
| O3 | Inputs watched | Each batch is compared with the training data, with a written threshold | runs again | Use the window that the delivery documents. Ten later windows: at most one false alarm; a change that is real and named is no false alarm. Multiply the column named in the judge notes by 1.5 over one full window: the alarm, or the contract of D2, names it | DV 4, FL, card 14 |
| O4 | Outcomes watched | When the true outcomes arrive they are joined with the stored predictions, and a drop below a written threshold raises an alarm | runs again | True outcomes: quiet, or a real drop. Outcomes shuffled over one full documented window: the alarm fires | SH 4.5.1, FL 3.4, cards 13 and 15 |
| O5 | Every alarm has its action | Each alarm leads to one written first action that the reader can carry out | runs again | List the alarms in the code; each has its line in the instructions, and the command it gives exists | SRE 6 and 1 |
| O6 | Retraining decided | One command retrains; when to do it is written and rests on a measure of how the model ages; the gate L3 stands in its path | runs again | The command runs and makes a candidate; the measure is in the results; a broken training file is refused | Z 8, SH 4.5.1, TS Model 4, BD, TD, card 16 |
| O7 | Something to use on a bad day | When the input is refused or the model is missing, the user receives a stated fallback, marked as such | runs again | Refuse a batch or hide the model: the output exists, or the instructions name what to use, and the user is told | SRE B, SH 4.5.2 |
| W1 | One-page card | For whom, for what, unfit uses, data, results, known limits | always | The six are in one place, and the limits are specific to this model | MC 4, RF 8 |
| E1 | Nothing superfluous | Every tool, dependency, file and option serves the task | always | Name what could be removed with every command still working. Met when it is less than a tenth of the code and holds no service and no dependency | SH 4.5.5, SRE 6, bonus card |
| E2 | The README tells the truth | What it says of results and behaviour is so | always | Take the five statements that matter most to the user and check each by running or in the files: all five hold | N5, RF 2 |

## Left out on purpose

Good practices whose need is absent for one small model: container image (when the model leaves the machine that built
it), web API (when somebody waits for the answer), feature store (several models sharing features), orchestrator
(several pipelines), canary traffic (many users), tracking server, GPU serving, infrastructure as code. A project that
has the need adds them; in this trial they would count under E1.

## Sources

Each was opened at its primary location on 2026-12-26 by a reading agent; sections are given in the table.

- **Z** Zinkevich, "Rules of Machine Learning", Google: https://developers.google.com/machine-learning/guides/rules-of-ml
- **TS** Breck et al., "The ML Test Score", IEEE Big Data 2017: https://research.google.com/pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf
- **G** Google Cloud, "MLOps: Continuous delivery and automation pipelines in machine learning": https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
- **DV** Breck et al., "Data Validation for Machine Learning", MLSys 2019: https://mlsys.org/Conferences/2019/doc/2019/167.pdf
- **SH** Shankar et al., "Operationalizing Machine Learning: An Interview Study", 2022: https://arxiv.org/pdf/2209.09125
- **FL** Rabanser et al., "Failing Loudly", NeurIPS 2019: https://arxiv.org/pdf/1810.11953
- **AM** Amershi et al., "Software Engineering for Machine Learning: A Case Study", ICSE-SEIP 2019: https://www.microsoft.com/en-us/research/wp-content/uploads/2019/03/amershi-icse-2019_Software_Engineering_for_Machine_Learning.pdf
- **SE** Serban et al., SE-ML catalogue, "Log production predictions": https://se-ml.github.io/practice/04-log_production.html; survey: https://arxiv.org/pdf/2007.14130
- **SRE** Google, "Site Reliability Engineering", chapters 1 and 6, appendix B: https://sre.google/sre-book/service-best-practices/
- **KN** Kapoor and Narayanan, "Leakage and the Reproducibility Crisis in ML-based Science", arXiv v1: https://arxiv.org/pdf/2207.07048
- **RF** Kapoor et al., "REFORMS", arXiv v2: https://arxiv.org/pdf/2308.07832
- **N** NeurIPS paper checklist (question numbers): https://neurips.cc/public/guides/PaperChecklist
- **DS** Gebru et al., "Datasheets for Datasets": https://arxiv.org/pdf/1803.09010
- **MC** Mitchell et al., "Model Cards for Model Reporting": https://arxiv.org/pdf/1810.03993
- **SF** Li et al., "The Silent Failures in Agentic Data Science", 2026: https://arxiv.org/abs/2610.14115 (half of 1,761
  pipelines written by agents hold at least one silent failure)
- **MB** Tran et al., "MLOps-Bench", Findings of EMNLP 2026: https://aclanthology.org/2026.findings-emnlp.1402.pdf
- **TR** Rubachev et al., "TabReD", ICLR 2025: https://arxiv.org/abs/2406.19380
- **TD** Vela et al., "Temporal quality degradation in AI models", Scientific Reports 2022:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9270447
- **BD** Shankar et al., "Moving Fast With Broken Data", 2023: https://arxiv.org/abs/2303.06094
- **card n** "MLOps concepts for data scientists", 16 cards sent by Axel (futureproofds.com/mlops), a secondary source that
  agrees with the primary ones on the lines where it is cited
- Also read: Sculley et al., "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015; Sato et al., "Continuous
  Delivery for Machine Learning", 2019; Pineau et al., "Improving Reproducibility in Machine Learning Research", 2020

The two science checklists (KN, RF) are written for research claims; using them for a delivered model is this project's
transfer. The checks are this project's own proposals.
