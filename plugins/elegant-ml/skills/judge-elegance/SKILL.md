---
name: judge-elegance
description: Score how elegant a solution to an ML, optimisation or AI problem is, on the 7-criteria rubric (optimises the true goal, theory-grounded, few parameters, interpretable, beats a strong baseline, cheap to reproduce, calibrated uncertainty), with evidence for every score, a claimed pass from the source and a verified pass after reproduction, and red flags for pseudo-elegance (leakage, weak baselines, hidden capacity, leaderboard overfitting). Use whenever someone asks whether a method, paper, Kaggle solution or model is elegant, better, simpler or worth reproducing, compares two approaches to the same problem, or wants a candidate from find-elegant ranked, even if the word "elegant" is never used.
---

# Judging elegance

An elegant solution solves the real problem with the least machinery, and its structure comes from understanding the
problem. The rubric turns that into seven checkable criteria. Read `references/rubric.md` (in this skill's folder)
before scoring: it holds the 0/1/2 anchors, the scoring bands, the gates and the scorecard format.

## Why independence matters

Whoever found or built a solution wants it to win. The judge should be a different agent from the finder and the
reproducer, and should receive the candidate and its sources only, without their reasoning. When agents are
available, hand the job to the `case-judge` agent with that brief. When you must judge your own work, say so in the
scorecard.

## Procedure

1. **Pin the problem.** One paragraph: the decision or prediction, the judged metric, the data (size, granularity,
   period), the constraints. If the source does not state the judged metric, that is the first finding.
2. **Read the primary source.** The paper (abs, HTML or PDF), the write-up, the code. Secondary summaries only point
   to it. Note page, table or line for every number you will use.
3. **Write the two objective lines**: what is optimised, what is judged. GOAL follows from comparing them.
4. **Identify the strongest baseline** for this problem (rubric, BASE) and check whether the source ran it, tuned,
   out of sample, with uncertainty.
5. **Score each criterion** with its evidence. Score conservatively: a claim you cannot locate in the source scores
   as if absent, and a score you hesitate between takes the lower value with the reason in "Open checks".
6. **Look for red flags** from the rubric's pseudo-elegance list, in the code when there is code (split logic,
   feature construction, normalisation, seeds).
7. **Write the scorecard** in the rubric's format, pass `claimed`. After a reproduction (skill `reproduce-case`),
   score again from the case's own runs, pass `verified`, and put both rows side by side.
8. **Verified pass only: check provenance.** Read `choices.md` and `results/runs.jsonl`: the sheet's choices are the
   ones the scores must follow, and each number you score should come from a recorded run with exit code 0 on a clean
   tree. Check that each finding of `reviews/choices-review.md` was resolved in the sheet before the first run.
   Spot-check about twenty numbers of the write-up against `results/` and list the ones you cannot locate. Read the
   lint output when the brief carries it.
9. **Record alternative readings** of any anchor or frozen choice that would move a score, with the score each gives.
   They show how fragile the verdict is; the pre-set reading governs.

## Comparing candidates

Score each candidate separately, then put the scorecards in one table with the verdicts. When two candidates solve
slightly different problems (a shorter horizon, a cleaned subset), say which problem each solved before comparing:
the rubric's "elegance by omission" flag exists for this.

## Output

The scorecard (or a table of scorecards), then three lines: the verdict, the single criterion whose evidence is
weakest, and the check that would settle it. When the scorecard belongs to a case, the caller saves it verbatim in
`reviews/judge.md` and copies it into the case write-up (skill `write-case`).
