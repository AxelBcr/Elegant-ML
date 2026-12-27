---
title: "Two whole numbers against FunSearch: online bin packing"
slug: bin-packing-two-thresholds
status: not-reproduced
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
score_verified: 11/14
rubric: 0.2.0
plugin_version: 0.5.0
updated: 2026-12-27
---

# Two whole numbers against FunSearch: online bin packing

## At a glance

- **Verdict**: not-reproduced (simplification: BASE gate)
- **Score**: verified 11/14; claimed 7/14; rubric 0.2.0
- **Deciding choice**: when the two integers are chosen; flips if they are chosen again for every instance after seeing it (tested by rerun)
- **Regime**: independent items from a known law, 5,000 items (Weibull) or 500 (uniform), every bin stays open; laptop CPU, under four minutes
- **Main failure**: with integers fixed in advance, the rule ties FunSearch's c14: gap 0.008 % [-0.0001, 0.0171], where the source reports 0.12 %
- **Checks**: script lint 0.5.0 clean 2026-12-27; judge verified 2026-12-27

## In one paragraph

Items arrive one by one and each must go into a bin at once. In 2023 DeepMind's FunSearch had a language model evolve
packing rules that beat Best Fit; a 2025 paper answered with a rule of two whole numbers and reported that it beats them.
With the two numbers fixed in advance, none of the paper's five gaps comes back within tolerance; with the numbers chosen
again for each instance after seeing it, all five do. An older rule was missing from the comparison: Sum-of-Squares, from
1999, with nothing to set, uses fewer bins than FunSearch's c14 and than the two thresholds on the 5,000-item Weibull
problem, on 1,000 new instances and on average over DeepMind's own five. It needs many items: on the 500-item uniform
problem it comes after Best Fit, and the two thresholds win.

In pictures: [a page to play with](report/play.html), to download and open. It packs DeepMind's own items with three of the
rules, live.

## The problem

- **Decision**: items arrive one at a time; each goes at once into an open bin with room, or into a new bin.
- **Judged metric**: number of bins used. Shown as the excess over the lower bound (total size / capacity, rounded up).
- **Data**: DeepMind's 25 public instances (5 Weibull, 20 from the OR-Library), and 1,000 instances per distribution
  simulated here: Weibull(3, 45) cut to whole sizes, bins of 100, 5,000 items; Uniform{20..100}, bins of 150, 500 items.
- **Constraints**: no look ahead, no item moved later, every bin stays open.

## The elegant solution

For an item of size $s$ and a bin with room $r$, look at the hole that would be left, $g = r - s$:

1. $g \le a$: the bin is almost exactly filled. Take the fullest such bin.
2. $a < g \le b$ (or $g < b$ in the first-fit version): banned. The hole is too large to forget and too small for a
   later item.
3. $g$ beyond $b$: room stays for a later item. Take the emptiest such bin (worst fit) or the first one (first fit).
4. Only banned bins left: open a new one. When the item is so large that even an empty bin would end in the banned band,
   the published listing gives it to the first bin with room.

Published integers: $a = 1$, $b = 21$ (worst fit) for the Weibull items; $a = 5$, $b = 24$ (first fit) for the uniform.

**The older rule, Sum-of-Squares.** With $N(h)$ the number of open bins filled to level $h$ and $C$ the capacity,
put each item where $\sum_{0<h<C} N(h)^2$ ends smallest; ties go to the highest level. The square makes a tall pile of
bins at one level expensive, so the open bins stay spread over all levels, and most items soon find a bin they fill
exactly. No number to set, no knowledge of the size law. Csirik et al. prove that, as items grow, its waste stays small
against their number on every discrete law where the best packing's does.

## Baselines

- **BestFit**, FirstFit, WorstFit: no parameter.
- **c14** and **c12**: the heuristics FunSearch evolved for these two distributions, copied from DeepMind's notebook.
- **EoH**: the Weibull heuristic of a later LLM search, copied from the source paper (Algorithm 3).
- **Sum-of-Squares** (1999), above, and **SS'** (same authors), which never makes a level no items can complete. The two
  differ on the uniform sizes.
- **Weighted Sum-of-Squares**, the reviewer's baseline: levels few items can still complete weigh more. Two parameters,
  25 settings tried on 100 development instances (`choices.md`).

## Why it is elegant

Claimed pass, from the source alone (`reviews/choices-review.md`): 7/14. Verified pass, by an independent judge after the
runs (`reviews/judge.md`):

| Criterion | Claimed | Verified | Evidence |
|---|---|---|---|
| GOAL | 2 | 2 | the integers are searched on the judged count of bins |
| THEORY | 1 | 1 | a mechanism in words, supported by the ablation; the thresholds come from a search |
| PARAMS | 1 | 2 | two integers, stable over 200 resamples |
| READ | 2 | 2 | every placement follows from three cases |
| BASE | 0 | 0 | loses to a Sum-of-Squares variant on Weibull |
| COST | 1 | 2 | public data, scripted, minutes on a desktop CPU |
| UNC | 0 | 2 | the interval this case built covers 96.0 and 95.8 % for 95 % announced |

Total 11/14, verdict **simplification**: BASE at 0 caps it. Against the source's own family of rivals, without any
Sum-of-Squares, BASE would be 1 and the total 12/14. UNC belongs to this case; the published rule gives no forecast, and
counts 9/14 with UNC at 0.

## Results

The targets, 1,000 new instances per distribution, integers fixed at their published values (`results/main.json`). A gap
is the share of bins the rule saves against the rival, with its 95 % paired bootstrap interval.

| Gap in bins | Source's claim | Reproduced | Tolerance | Match |
|---|---|---|---|---|
| T1 (key), Weibull, against c14 | 0.12 % (p. 14) | 0.008 [-0.0001, 0.0171] | 0.05 | no |
| T2, Weibull, against EoH | 0.15 % (p. 14) | 0.043 [0.0359, 0.0506] | 0.05 | no |
| T3, Weibull, against BestFit | 3.39 % (p. 14) | 3.181 [3.1692, 3.1923] | 0.20 | no |
| T4, uniform, against c12 | 0.71 % (p. 14) | 0.135 [0.1035, 0.166] | 0.15 | no |
| T5, uniform, against BestFit | 2.71 % (p. 14) | 2.144 [2.104, 2.1853] | 0.20 | no |

The setup itself is exact: on DeepMind's public instances the code gives the four means printed in their notebook (BestFit
2067.0 and c14 2001.4; BestFit 212.0 and c12 207.45, `results/setup.json`). Summarised as the source does, against
BestFit, this run says the same: on Weibull the rule saves 3.180 % in mean and 3.185 % in median against 3.172 and 3.168 % for c14; on uniform
2.145 and 2.326 % against 2.013 and 1.932 % for c12.

**The status is a decision taken after the results.** The frozen sheet names not-reproduced when T1 is contradicted and
partly-reproduced when at least one target matches. Here T1 is inconclusive and none matches, a case it left out; with
zero matches out of five the write-up takes not-reproduced.

**A likely explanation of the smaller gaps.** The source gives one pair of integers per distribution (p. 14) and also says
they were "selected separately for each problem instance" (p. 15), where "instance" can mean the distribution or the draw.
Read as one choice per draw, made after seeing it, the five gaps come back within tolerance: 0.112, 0.147, 3.281, 0.730 and
2.727 (`results/hindsight.json`, the run the sheet sets aside for a missed target). On Weibull, sizes rounded to the nearest
integer bring them closer still (post hoc, below). A packer who meets the items one by one cannot make that choice. The
authors' code was out of reach, so their procedure stays unconfirmed.

**The rules on the same instances** (excess over the lower bound, %; WorstFit and SS' are in `results/main.json`):

| Rule | Numbers to set | Weibull, 5,000 items | Uniform, 500 items |
|---|---|---|---|
| Weighted Sum-of-Squares (reviewer) | 2 | **0.44** | 5.75 |
| Sum-of-Squares (1999) | 0 | 0.54 | 6.75 |
| Two thresholds (2025) | 2 | 0.69 | **2.89** |
| FunSearch, c14 or c12 (2023) | evolved code | 0.70 | 3.03 |
| EoH (2024) | evolved code | 0.74 | |
| Best Fit | 0 | 4.00 | 5.14 |
| First Fit | 0 | 4.32 | 5.56 |

Against the strongest rival of each distribution, the two thresholds use 0.251 % more bins on Weibull (gap -0.251
[-0.2577, -0.2443]) and 0.135 % fewer on uniform. The frozen BASE rule scores that 0.

**How many items decides** (`results/size.json`). Sum-of-Squares starts behind and never stops improving; the two
thresholds level off, because their banned band keeps losing a little space for ever.

![Excess over the lower bound against the number of items, for four rules and two size laws](results/fig_items.png)

| Excess, % | 100 items | 500 | 5,000 | 100,000 |
|---|---|---|---|---|
| Weibull: Sum-of-Squares | 12.45 | 4.52 | 0.55 | 0.03 |
| Weibull: two thresholds | 12.53 | 3.53 | 0.69 | 0.39 |
| Weibull: Best Fit | 6.48 | 4.92 | 3.99 | 3.77 |
| Uniform: Sum-of-Squares | 13.81 | 6.78 | 1.01 | 0.05 |
| Uniform: two thresholds | 8.13 | 2.92 | 1.47 | 1.31 |
| Uniform: Best Fit | 7.07 | 5.20 | 4.46 | 4.36 |

**Ablations** (`results/ablations.json`, share of bins the full rule saves against the cut one):

- The banned band carries the gain: it saves 2.777 % of the bins on Weibull and 1.949 % on uniform.
- The tolerance on tight fits matters where few items fill a bin exactly: against exact fits only, it saves 0.100 % on
  Weibull and 6.164 % on uniform.
- The order past the band matters a lot, against what the sheet expected (0.12 point): on Weibull, worst fit saves 1.786 %
  against first fit and 3.924 % against best fit, with the same band.
- Few small items is the condition: on Uniform{1..100} the published integers use 0.854 % more bins than Best Fit; integers
  chosen again save 0.113 %.

**The two integers.** Chosen again on development instances they come out as 1 and 20 (Weibull) and 6 and 21 (uniform, last
banned hole), and score the same as the published ones. Over 200 resamples of those instances $a$ stays at 1 (Weibull)
or 5 to 6 (uniform), and the last banned hole moves between 19 and 24, then 21 and 25 (`results/choices.json`).

**Transfer** (`results/transfer.json`). Moved unchanged to Weibull(5, 60) in bins of 300, the rule saves 1.260 % on Best Fit
and loses 0.709 % to Sum-of-Squares, which needs no change. Chosen again there (1 and 39, with first fit
past the band in place of worst fit), it saves 0.054 % on Sum-of-Squares. On Uniform{40..120}
in bins of 250, integers chosen again save 2.355 % on the best rival.

**How many bins to have ready.** An interval from 200 development instances covers 96.0 % of the 1,000 Weibull instances
and 95.8 % of the uniform ones, for 95 % announced.

**Alternatives of the sheet.** Rounding sizes to the nearest integer moves T1 to 0.027 % and opening a new bin for items too
large for the band to 0.009 %: neither reaches the tolerance. Rounding brings one target back, T3, at 3.281 % for 3.39 %
claimed: with that choice the status would be partly-reproduced. Per instance, T1 fails too: the rule uses fewer bins than
c14 on 42 % of the Weibull instances, as many on 15 %, and the sheet asked for more than half.

## Reproduction

```bash
uv sync
uv run python -m bin_packing_two_thresholds.fetch
for p in setup main choices ablations transfer hindsight size post_hoc; do
  uv run python -m bin_packing_two_thresholds.run --part $p
done
uv run python -m bin_packing_two_thresholds.figures
uv run python report/data.py    # the figures of the page
uv run pytest
```

About five minutes in all on 4 threads of a Ryzen 7 7700 (`results/runs.jsonl`). The fast simulator gives the same number of
bins as DeepMind's own loop for every rule, c14 included (`tests/`).

## Post hoc

- 2026-12-27, chosen by the author after the results: Sum-of-Squares against c14 directly. It saves 0.159 % of the bins
  [0.1505, 0.1669] on the 1,000 Weibull instances, with fewer bins on 84 % of them. On DeepMind's own five instances it
  averages 1997.4 bins against 2001.4, with fewer on four and more on one (`results/post_hoc.json`). The searches made for
  this case found no publication of that comparison.
- 2026-12-27, asked by the judge after the results: integers chosen for each draw with hindsight, sizes rounded to the
  nearest integer. The three Weibull gaps become 0.122 % against c14, 0.146 % against EoH and 3.372 % against BestFit, for
  0.12, 0.15 and 3.39 % in the source (`results/post_hoc.json`). Together, hindsight and rounding are enough to
  recover the three gaps: a likely explanation, the authors' procedure being unconfirmed.

## Lessons

- Before a new rule, look for the old one: a 1999 rule with nothing to set was missing from the comparisons that made this
  problem known.
- A number chosen after seeing the instance it is scored on is part of the score. In this case's own hindsight run it is
  worth about 0.1 point of a 0.112 gap on one problem and 0.6 of 0.730 on the other.
- Keeping options open can be a rule by itself: spreading the open bins over all levels plans for every size without
  naming any.
- Say how many decisions the method needs before it pays. The ranking here turns between 500 and 5,000 items.

## Limits and open checks

- The size law is known and constant, and every bin stays open; closing bins or a drifting law would need new runs.
- The truncation of Weibull sizes is inferred from DeepMind's public instances (mean 39.75, computed from the
  fetched notebook; truncation gives 39.68). The source may have rounded (see Post hoc).
- WorstFit uses 8.6 % more bins than Best Fit here and seems to sit near it in the source's Fig. 10d, read by eye: this
  case found no description of its variant.
- The interval of T1 reaches 0 by a hair; more instances would settle its sign, far below the 0.12 % claimed.
- A published result with Sum-of-Squares on these two distributions may exist and have escaped the search.
- The authors' code (gitlab.inria.fr) would settle how the integers were chosen.

## Sources

1. Herrmann, J. and Pallez, G., [An In-depth Study of LLM Contributions to the Bin Packing Problem](https://arxiv.org/abs/2510.27353),
   arXiv 2510.27353v2, CC BY 4.0: the two-threshold rule, its integers, the five gaps, the EoH listing.
2. Romera-Paredes, B. et al., [Mathematical discoveries from program search with large language models](https://doi.org/10.1038/s41586-023-06924-6),
   Nature 2024, and its [bin packing notebook](https://github.com/google-deepmind/funsearch/tree/main/bin_packing) (Apache-2.0
   and CC BY 4.0): c12, c14, the 25 instances, the four setup means.
3. Csirik, J. et al., [On the Sum-of-Squares Algorithm for Bin Packing](https://arxiv.org/abs/cs/0210013), J. ACM 2006: the rule
   introduced in 1999, its variant SS', its theorems.
