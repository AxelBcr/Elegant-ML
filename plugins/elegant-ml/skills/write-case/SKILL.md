---
name: write-case
description: Write up an elegant-solution case as a Markdown file under cases/<slug>/README.md - YAML front matter (status, data with licence and hash, claimed and verified elegance scores), the problem and its judged metric, the elegant solution with the theory behind it, baselines, scorecards, a claimed-versus-reproduced results table, the reproduction plan or commands, lessons and limits - and keep the cases index current. Use whenever a solution found, judged or reproduced should be recorded, when the user describes an approach that worked (or failed) and wants it kept as a case, or asks to document, summarise or publish a reproduction, even if they only say "note this" or "write it up".
---

# Writing up a case

A case records one problem and one elegant solution to it so that another agent can understand why it works and
rerun it. It lives in `cases/<slug>/` of the project: the write-up in `README.md`, the frozen-choices sheet in
`choices.md`, the reproduction code beside them (skill `reproduce-case`). The templates are
`${CLAUDE_SKILL_DIR}/assets/case-template.md` and `${CLAUDE_SKILL_DIR}/assets/choices-template.md`; copy them and
fill every section.

## The card

The `## At a glance` section is the first thing a reader meets, and many read nothing else. It has six lines in a
fixed order (verdict, score, deciding choice, regime, main failure, checks), so a reader can state the verdict, why it
holds and where it would flip within two minutes.

- The verdict label comes first, before the score: a BASE gate or a not-reproduced status overrides any band.
- Show the claimed score beside the verified one whenever they differ by 2 or more; a large gap is evidence about the
  source, and hiding it behind one number misleads.
- The deciding choice is the row of `choices.md` (or the judge's alternative reading) that would flip the verdict.
  Label its flip test `tested by rerun` only when a run under the alternative exists, `argued` when reasoning alone
  supports it, `not run` otherwise; readers weigh the three very differently.
- The regime line says where the verdict holds (data size, hardware, time budget), because the same method can win
  on small data and lose at scale.
- The lint checks that the card agrees with the front matter, so update both together.

## When to write it

- **Planned**: right after `find-elegant` and `judge-elegance` pick a candidate. The write-up then holds the problem,
  the solution, the claimed scorecard and the reproduction plan; results stay "pending".
- **Reproduced, partly reproduced, not reproduced**: after `reproduce-case`. Fill the results table and the verified
  scorecard. A failed reproduction is a result worth recording as carefully as a success: say what differed and
  what you tried.

## Rules for the write-up

- **Numbers carry their source**: a paper's number cites its table or page; a reproduced number names the command
  and output file that produced it.
- **The judged metric comes first.** State it before the method; every result row reports it, with proxy metrics
  beside it.
- **Equations in LaTeX** (`$...$`, `$$...$$`), with every symbol defined once, with units.
- **Real versus simulated**: say which parts of the data are real and which are simulated, and the generating
  process of the simulated parts, because a simulation drawn from the winning model's own family favours it.
- **Tolerances before results**: the results table's tolerance is set in the plan, before the run, so the match
  column cannot be tuned afterwards.
- **Lessons generalise**: write the problem features that call for this pattern (small data, a known mechanism, a
  decision cost that differs from the forecast loss) so a future search can match them.
- **Plain style**: short sentences, no hype words ("revolutionary", "powerful"); a limit is stated as a fact.
- **Data and licence**: public data or the user's own only; record the licence and the download URL, and fetch it
  with a script. Data files are never committed.
- **Post hoc stays apart**: an analysis chosen after the first run goes into the "Post hoc" section with its date and
  approver, and never changes the verdict or the scores; otherwise the pre-set rules would bend to the result.
- **Rubric version**: `rubric` in the front matter is the version line of the rubric the latest scorecard used, so a
  later rubric change cannot silently move an old score.

## The cases index

`cases/README.md` holds one row per case. Add or update the row whenever a case changes status:

```markdown
| Case | Domain | Status | Claimed | Verified | Updated |
|---|---|---|---|---|---|
| [<title>](<slug>/README.md) | <domain> | <status> | <x/max> | <x/max or n/a> | <YYYY-MM-DD> |
```

## The dropped-candidates log

`cases/DROPPED.md` lists every candidate that never became a case, with the stage and reason it was dropped
(licence, login required, cost, weak evidence, claim reversed, merged, rejected by the owner). Append to it after each
search and each shortlist decision. Without it, a claim such as "no exemplary case found" has no denominator: the
library shows its survivors only.

## Checklist before calling it done

- Front matter complete; `slug` equals the folder name; `status` matches the results table; `rubric` set.
- Card present and in step with the front matter.
- `choices.md` committed before the first run (cases built under plugin 0.3.0 or later).
- `reviews/choices-review.md` committed before the first run and `reviews/judge.md` saved after the last (cases built
  under plugin 0.3.1 or later).
- Every number has a source or a command.
- Claimed scorecard present; verified scorecard present when status is beyond `planned`.
- Reproduction section runnable as written (or the plan specific enough to implement without guessing).
- The lint passes with no error:
  `python ${CLAUDE_SKILL_DIR}/../reproduce-case/scripts/lint_case.py cases/<slug>`.
- Index row added or updated; dropped candidates appended to `cases/DROPPED.md`.
