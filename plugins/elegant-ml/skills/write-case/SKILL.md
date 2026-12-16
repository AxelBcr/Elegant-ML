---
name: write-case
description: Write up an elegant-solution case as a Markdown file under cases/<slug>/README.md - YAML front matter (status, data with licence and hash, claimed and verified elegance scores), the problem and its judged metric, the elegant solution with the theory behind it, baselines, scorecards, a claimed-versus-reproduced results table, the reproduction plan or commands, lessons and limits - and keep the cases index current. Use whenever a solution found, judged or reproduced should be recorded, when the user describes an approach that worked (or failed) and wants it kept as a case, or asks to document, summarise or publish a reproduction, even if they only say "note this" or "write it up".
---

# Writing up a case

A case records one problem and one elegant solution to it so that another agent can understand why it works and
rerun it. It lives in `cases/<slug>/` of the project: the write-up in `README.md`, the reproduction code beside it
(skill `reproduce-case`). The template is `assets/case-template.md`; copy it and fill every section.

## When to write it

- **Planned**: right after `find-elegant` and `judge-elegance` pick a candidate. The write-up then holds the problem,
  the solution, the claimed scorecard and the reproduction plan; results stay "pending".
- **Reproduced, partly reproduced, not reproduced**: after `reproduce-case`. Fill the results table and the verified
  scorecard. A failed reproduction is a result worth recording as carefully as a success: say what differed and
  what you tried.

## Rules for the write-up

- **Numbers carry their source**: a paper's number cites its table or page; a reproduced number names the command
  and output file that produced it.
- **The judged metric comes first.** State it before the method; every result row reports it, and proxy metrics
  appear beside it, never alone.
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

## The cases index

`cases/README.md` holds one row per case. Add or update the row whenever a case changes status:

```markdown
| Case | Domain | Status | Claimed | Verified | Updated |
|---|---|---|---|---|---|
| [<title>](<slug>/README.md) | <domain> | <status> | <x/max> | <x/max or n/a> | <YYYY-MM-DD> |
```

## Checklist before calling it done

- Front matter complete; `slug` equals the folder name; `status` matches the results table.
- Every number has a source or a command.
- Claimed scorecard present; verified scorecard present when status is beyond `planned`.
- Reproduction section runnable as written (or the plan specific enough to implement without guessing).
- Index row added or updated.
