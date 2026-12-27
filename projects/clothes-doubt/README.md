# Clothes doubt

A shop sorts photos of clothes into 10 classes with a small network. It can trust the network, or send the photo to a
person. A person costs 1. A wrong label costs `c`, which the shop may change any day.

**The rule**

1. Divide the network's ten outputs by one number `T`, about 2, fitted once on 10,000 labelled photos kept aside.
2. Turn them into probabilities. The doubt is 1 minus the highest one.
3. Ask a person when the doubt is above `1/c`.

## Results

In pictures: [the notebook](report/report.ipynb), and [a page to play with](report/play.html), to download and open. Cost per
1,000 test photos, mean of 5 trainings, with 90 percent intervals on the mean over the 8 values of `c`:

| Arm | c = 2 | c = 3 | c = 5 | c = 10 | c = 20 | c = 30 | c = 50 | c = 100 | Mean | Mean minus tuned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| temperature | 214 | 281 | 352 | 440 | 517 | 566 | 639 | 734 | 468 (448 to 489) | +7.0 (+2.0 to +12.2) |
| raw | 217 | 292 | 394 | 560 | 773 | 927 | 1188 | 1670 | 752 (705 to 798) | +291.6 (+256.5 to +326.1) |
| tuned | 216 | 283 | 356 | 440 | 519 | 565 | 634 | 674 | 461 (444 to 478) | +0.0 (+0.0 to +0.0) |
| tuned at 10 | 335 | 348 | 374 | 440 | 571 | 703 | 966 | 1623 | 670 (631 to 709) | +209.1 (+181.5 to +236.1) |
| isotonic | 216 | 283 | 356 | 440 | 518 | 565 | 634 | 674 | 461 (444 to 478) | -0.2 (-0.4 to -0.0) |
| never ask | 219 | 329 | 549 | 1097 | 2195 | 3292 | 5487 | 10974 | 3018 (2900 to 3141) | +2557.0 (+2449.7 to +2670.3) |
| always ask | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 (1000 to 1000) | +539.1 (+521.6 to +555.8) |

Temperature is the rule above; raw is the same with `T = 1`. Tuned is the raw-doubt threshold that is cheapest on the same
10,000 photos, chosen for each `c`; tuned at 10 keeps one. Isotonic: a rising staircase from raw doubt to share of errors.

- **The verdict**, by the bar committed before any result (`BAR.md`): **undecided**. The rule costs 7.0 more than the tuned
  threshold (2.0 to 12.2); a tie needed that whole interval between -10 and +10. All 5 trainings lean the same way, by 4 to 12.
- **The loss sits at `c = 100`**: 734 against 674. From 2 to 50 the two stay about 5 apart at most. At `c = 100` the
  rule trusts every photo with a doubt under 1 percent, and there one number falls short: between 0.1 and 1 percent, the
  doubt averages 0.4 percent while 1.2 to 2.2 percent of the labels are wrong, so asking was cheaper (`reliability.csv`).
- **`T` is worth having**: without it the same rule costs 285 more (251 to 317).
- **When `c` changes**, the rule needs nothing. A threshold tuned at `c = 10` and kept costs 202 more than the rule (176 to
  227). The luckiest stale threshold, tuned at 30, still costs 86 more (`stale.csv`).
- **The staircase needs no retuning either**, and it costs the same as the tuned threshold. With 10,000 labelled photos it
  is the cheaper choice. One number wins with 100 or 300, in each of the 5 trainings (`few_calibration.csv`, means):

| Labelled photos | 100 | 300 | 1,000 | 3,000 | 10,000 |
| --- | --- | --- | --- | --- | --- |
| temperature | 483 | 468 | 465 | 467 | 468 |
| tuned | 641 | 541 | 471 | 467 | 461 |
| isotonic | 632 | 538 | 471 | 467 | 461 |

`T` in trainings 0 to 4: 1.91, 2.15, 2.01, 2.06, 1.99, each with a standard error of 0.04. Wrong labels on the test photos:
11.2, 10.8, 10.7, 11.1, 11.0 percent (`temperatures.csv`). Between passes 13 and 40 of training 0, the validation error
falls from 11.4 to 9.9 percent while the validation loss rises from 0.309 to 0.361: more labels are right, and the doubt
says less (`train_log_seed0.jsonl`).

## Run

```bash
uv sync
uv run clothes     # fetch (31 MB), train, evaluate: 80 seconds on 2 threads, writes all of results/
uv run pytest      # one step alone: uv run clothes fetch, or train, or evaluate
```

## Limits

- A person is taken to be always right, at a fixed price.
- The intervals cover the draw of test photos. The five trainings, each with its own split, show the rest.
- The explanation of the loss at `c = 100`, and the finer bins that show it, came after the test was read.
- Calibration and test photos come from one source. A shop fits `T` on its own photos.
- Exact copies among the 70,000 images: 0. Near copies remain to be counted.

## Credits

Guo, Pleiss, Sun, Weinberger, *On Calibration of Modern Neural Networks*, 2017, [arXiv:1706.04599](https://arxiv.org/abs/1706.04599).
C. K. Chow, *On optimum recognition error and reject tradeoff*, IEEE Transactions on Information Theory 16(1), 1970.
Images: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), some of them copied in `results/`, under this licence:

> The MIT License (MIT) Copyright © 2017 Zalando SE, https://tech.zalando.com
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
