---
name: watch-training
description: Judge a model while it trains and find what is wrong with it, on one live page in the browser. Says whether it beats a simple rival beyond the noise, whether the validation score can be believed (copies from training, a column that holds the answer, shared units), which classes or groups are missed with their worst examples, whether more data or a larger model is the next thing to try, and what happened inside (NaN, explosion, collapsed learning rate, slow loading). Works for networks, boosted trees and any model scored in rounds, with the signs to log for each family (forecasting, clustering, Bayesian, reinforcement, generative, fine-tuning). One Python file copied into the project; it also saves the page and gives scripts an exit code. Use whenever a training is started, takes more than a minute, or goes wrong, when someone asks how good a training is, whether to stop it, why it plateaus, whether a score is too good, or what to try next.
---

# Judging a training

A falling loss says that something is being learned. It leaves four questions open: is the model better than a simple
rule, can its score be believed, who is missed, and what holds it back. This page answers them in that order.

## Add it to the training code

Copy `${CLAUDE_SKILL_DIR}/scripts/watch.py` beside the training code, then add these lines:

```python
from watch import Run, png
run = Run("runs/a.jsonl", y_val, classes=["cat", "dog"], about="Tells cats from dogs", name="first try", steps=2000,
          rival=("nearest neighbour", answers_of_the_rival), groups=camera_of_each_example, show=lambda i: png(images_val[i]))
run.check(x, y, x_val, names=columns, units=(patients, patients_val))      # once, before the first step
run.step(loss=loss, grad_norm=norm, lr=rate, examples=seen)                # at every step, tree or round
run.eval(probabilities_val, train=(probabilities, y))                      # about 20 times per run
run.end()
```

- `rival` is the best simple method, with its answers on the same validation examples: the gap is then measured example
  by example, with its noise. Without a rival there is no verdict. A rival known only by its error is a number there.
- `y_val` holds the answers: whole numbers that `classes` names, or measures when `classes` is left out. The error is
  then the mean distance, and the scores are the answers themselves.
- `check` compares the training and validation sets. Give it the inputs as numbers, the same rows as the model reads.
  `units` says who or what each row comes from (patient, shop, author): leave it out and the page says "not measured".
- `groups` is the cut that matters to the people concerned: region, device, age. A class is a group already.
- `show(i)` returns the picture of validation example i (`png` takes rows of grey values from 0 to 255) or a short text.
- `train` takes the scores and answers on training examples; 3,000 of them are enough.
- `unit="tree"` names the step. Any other name given to `step` or `eval` gets its own curve, and `guides={"kl": 0.02}`
  draws a level on it. Read `references/signs.md` for what to log in each family of models: the loss is a poor guide
  for reinforcement, generative models, clustering and Bayesian sampling.

## Three commands

```bash
python watch.py runs/a.jsonl                            # the live page; --against runs/b.jsonl draws an earlier run too
python watch.py runs/a.jsonl --save runs/a.html         # the same page as one file, readable offline
python watch.py runs/a.jsonl --check                    # verdict and alarms as text; exit 1 when a STOP alarm stands
```

As an agent: start the training in the background, give the user the address of the page, and run `--check` after the
first tenth of the steps, then at each quarter. On exit 1, stop the training and fix the cause before starting again.
At the end, save the page and give its path with its verdict, word for word. Read the `check` lines first: a copied
example or a column that holds the answer makes every other figure worthless.

## The page

One line on top gives the verdict, one line under it the reserve or the next trial. A slider moves the whole page to any
step; coloured marks above it show when an alarm rang. It speaks French in a French browser, English elsewhere.

| Tab | Question | What it shows |
|---|---|---|
| Verdict | better than the rival? | validation error, the rival's, their gap with its noise (2 standard errors, same examples) |
| Trust | can the score be believed? | margin of chance, copies, the strongest single column, shared units, error against the rival, announced confidence, doubtful labels |
| Missed | who is missed? | error of each class and group beside the rival's; a tap opens its worst examples and what it is most often taken for |
| Limit | what holds it back? | the error already there in training, and what validation adds |
| Engine | what happened inside? | loss, learning rate, gradient norm, speed, and your own curves |

`--against` places the other run at equal examples seen, and refuses a run whose rival, under the same name, has another
error: the two were scored on different examples.

## The alarms

An alarm stands until an evaluation passes without it. The first seven come before the verdict: they take its meaning away.

| State | Fires when | What to do |
|---|---|---|
| Stop | a loss, a gradient norm or an error is NaN or infinite | check the data of that batch; if it is clean, lower the rate |
| Stop | loss above 3 times its first value, after 5% of the steps | divide the learning rate by 10 |
| Look | no line for 60 s and for 10 times the longest wait so far | check that the process is alive |
| Look | over 5% of validation examples nearly equal to a training one | split again, copies on one side |
| Look | one unit (patient, shop) on both sides of the split | split again, each unit on one side |
| Look | one column ranks 99.5% of pairs right by itself | ask when that column is filled in; drop it if it comes after the answer |
| Look | error at a third of the rival's or below, or validation loss under half the training loss | look for the answer in the inputs |
| Look | mean loss of a tenth of the run within 2% of the tenth before, and above half its first value | check that labels match inputs, then change the rate |
| Look | error above its best by 1.5 times the noise, twice in a row | keep the best checkpoint; add data or regularise |
| Look | a class or group missed over twice as often as the rest plus 5 points, 99.9% sure, twice in a row, after 30% of the run | open its examples, collect more like them |
| Look | validation loss above 1.5 times its best | divide the scores by a number fitted on validation, or stop earlier |
| Look | learning rate under 1% of its peak before 80% of the steps | check the schedule's length and unit (steps or epochs) |
| Look | gradient norm above 10 times its median so far | check that batch; clip the gradient |
| Look | speed under half its median so far | check data loading and what else runs on the machine |
| Look | first loss more than 50% away from ln(classes) | check labels, input scale and the size of the last layer |

"Doubtful labels" is a list for a person to open: the model is 90% sure, the rival agrees, and the label says
otherwise. Some of these labels are wrong, others are hard examples that both models miss.

## How far to trust it

Measured by `scripts/bench.py` on two problems: a small network on scikit-learn's digits, and boosted trees on
Californian homes. Thresholds were tuned on development seeds; the table `scripts/bench.csv` comes from fresh seeds.

- 80 healthy runs: 76 without any alarm; 4 with a false "too sure of itself" (2) or "a group is missed" (2). No false Stop.
- 150 runs with a planted fault that an alarm should name: 147 named. The 3 misses are a batch 100 times too bright.
- A class or region nearly absent, a column that holds the answer, copies across the split: 60 of 60. The earlier
  version of this page, which read the curves alone, named 2 of 80 faults of this kind, wrong labels included.
- An alarm can bring others with it: a rate 100 times too high also raises "overfitting" and "too sure of itself".
- The speed alarm follows the machine: the same seeds run again on a busier PC gave it on 4 healthy runs of 40, all other
  alarms unchanged.

The next trial is a lead that one more run can check. Measured on 48 fresh runs on Fashion-MNIST, against 3 times the
photos, 4 times the width and 3 times the steps: when it says "a larger model or more steps", one of those two was the
best of the three in 30 of 32 runs; when it says "more data", data was the best in 10 of 16. An earlier version that
chose between longer and larger was right 7 times in 24, so the page leaves that choice open.

The faults were planted by the author of the rules, on two small problems. Read a page without alarm as "none of these
signs so far".

Faults that raise no alarm:

- the answer spread over several columns, or a leak through the way the rows were chosen;
- a validation set that differs from real use, a wrong metric, or an error in the evaluation code itself;
- a group that nobody named in `groups`;
- a few wrong labels: the list of doubtful labels shows part of them.

The log holds the worst examples as they are: keep `runs/` out of git when the data is private.
