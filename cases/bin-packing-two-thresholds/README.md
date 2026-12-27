---
title: "Two whole numbers against FunSearch: online bin packing"
slug: bin-packing-two-thresholds
status: planned
domain: online decisions (packing)
problem: "place each arriving item in a bin at once, judged on the number of bins used"
sources:
  - arXiv:2510.27353v2 (Herrmann and Pallez, An In-depth Study of LLM Contributions to the Bin Packing Problem)
  - doi:10.1038/s41586-023-06924-6 (Romera-Paredes et al., FunSearch)
  - https://github.com/google-deepmind/funsearch (bin_packing notebook)
  - arXiv:cs/0210013v2 (Csirik et al., On the Sum-of-Squares Algorithm for Bin Packing)
data:
  name: FunSearch bin packing instances (OR3, Weibull 5k), and instances simulated here
  url: https://raw.githubusercontent.com/google-deepmind/funsearch/main/bin_packing/bin_packing.ipynb
  licence: Apache-2.0 (code), CC BY 4.0 (other material)
  sha256: eec45846a8661722addbb856179327cf2ede0bc502e32be4ad58a6ac54e0aca6
score_claimed: 7/14
score_verified: n/a
rubric: 0.2.0
plugin_version: 0.5.0
updated: 2026-12-27
---

# Two whole numbers against FunSearch: online bin packing

## The problem

- **Decision**: items arrive one at a time; each goes at once into an open bin with room, or into a new bin.
- **Judged metric**: number of bins used. Shown as the excess over the lower bound, total size / capacity rounded up.
- **Data**: 25 public instances of DeepMind's FunSearch notebook (real benchmark files, themselves simulated), and 1,000
  instances per distribution simulated here: Weibull(3, 45) in whole sizes, bins of 100, 5,000 items; Uniform{20..100},
  bins of 150, 500 items.
- **Constraints**: no look ahead, no item moved later, every bin stays open.

## The elegant solution

For an item of size $s$ and a bin with room $r$, look at the room that would be left, $g = r - s$:

1. $g \le a$: the bin is almost exactly filled. Take the fullest such bin.
2. $a < g \le b$ (or $g < b$ in the first-fit version): banned. The hole is too large to forget and too small for a
   later item.
3. $g$ beyond $b$: room stays for a later item. Take the emptiest such bin (worst fit) or the first one (first fit).
4. Only banned bins left: open a new one. When the item is so large that even an empty bin would end in the banned band,
   the published listing gives it to the first bin with room.

Two whole numbers: $a = 1$, $b = 21$ (worst fit) for the Weibull items; $a = 5$, $b = 24$ (first fit) for the uniform.

## Baselines

- **BestFit**, FirstFit, WorstFit: no parameter.
- **c14** and **c12**: the heuristics FunSearch evolved for these two distributions, copied from DeepMind's notebook.
- **EoH**: the Weibull heuristic of a later LLM search, copied from the source paper (Algorithm 3).
- **Sum-of-Squares** (1999): with $N(h)$ the number of open bins filled to level $h$, put the item where
  $\sum_{0<h<C} N(h)^2$ ends smallest; ties go to the highest level. No parameter. As items
  grow, on any discrete distribution whose best possible waste grows slower than the number of items, its waste does too.
- **SS'** (same authors): Sum-of-Squares that never makes a level no items can complete. It differs on the uniform sizes.
- **Weighted Sum-of-Squares**, the reviewer's baseline: levels few items can still complete weigh more. Two parameters,
  25 settings tried on development instances (`choices.md`).

## Reproduction

Plan: targets, tolerances, protocol, ablations in `choices.md`. Code: one simulator that scans the bins in opening order
and takes the first with the highest priority, as DeepMind's skeleton does, checked bin for bin against that skeleton;
one row per rule; seeds fixed; paired bootstrap. Budget: under one hour on 4 threads.

Risks: the truncation convention is inferred from public instances; the source chose (a, b) on the same distribution it
reports; the authors' code was out of reach.
