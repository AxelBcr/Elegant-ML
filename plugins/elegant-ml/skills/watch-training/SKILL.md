---
name: watch-training
description: Follow a model while it trains, on one live page that opens in the browser - a state line in plain words (Fine, Look, Stop) with the time left and a verdict at the end, the validation error against the best rival and against an earlier run, the loss curves, the worst examples of the latest evaluation, and ten alarms that each name their action (loss not a number, explosion, overfitting, no progress, leak, collapsed learning rate, slow data loading, dead process). One Python file, standard library only, copied into the project; it also saves the page as a file to keep and gives scripts an exit code. Use whenever a training is started, takes more than a minute, or goes wrong, when someone asks how the training is going, whether to stop it, why the loss is stuck, NaN or exploding, whether the model overfits, how two runs compare, or wants a dashboard, loss curves or live metrics without TensorBoard or an account, even when they only say "train it and tell me".
---

# Watching a training

A training that goes wrong usually shows it early, and the time after that moment is lost. This page says so in words
as soon as the log shows it.

## Add it to the training loop

Copy `${CLAUDE_SKILL_DIR}/scripts/watch.py` beside the training code, then add these lines:

```python
from watch import Run, png
run = Run("runs/a.jsonl", name="first try", about="Reads handwritten digits", steps=2000, classes=10,
          rival={"name": "nearest neighbour", "val_error": 0.011})
run.step(loss=loss, grad_norm=norm, lr=rate, examples=seen)                # at every training step
run.eval(train_loss=a, val_loss=b, val_error=c, worst=[                    # about 20 times per run
    {"id": i, "image": png(rows), "truth": "3", "said": "8", "sure": 0.97}, ...])
run.end()
```

- `about` says in one short line what the model does, for a reader who opens the page cold; `name` tells the runs apart.
- `steps` is the planned number of steps: the time left and most alarms are measured against it.
- `rival` is the best simple method, scored on the same validation set before the training starts. It gives the error
  its meaning, and the leak alarm needs it.
- `worst`: the 6 to 12 validation examples with the largest loss, chosen by the code. Give `text` where there is no
  image. `png` takes rows of grey values from 0 to 255. Keep `id` stable, so that the page says since when each one stays.
- `examples` is the total seen since the start. `val_error` is a share between 0 and 1 when `classes` is set.
- Leave out what the project does not have: its curve and its alarms disappear.

## Three commands

```bash
python watch.py runs/a.jsonl                            # the live page; --against runs/b.jsonl draws an earlier run too
python watch.py runs/a.jsonl --save runs/a.html         # the same page as one file, readable offline
python watch.py runs/a.jsonl --check                    # state and alarms as text; exit 1 when a STOP alarm stands
```

As an agent: start the training in the background, give the user the address of the page, and run `--check` after the
first tenth of the steps, then at each quarter. On exit 1, stop the training and fix the cause before starting again.
At the end, save the page and give its path with its verdict, word for word.

The page has five tabs (error, examples, loss, engine, alarms) and one slider that moves all of them to any step of the
run; the button beside it replays the run. It speaks French in a French browser, English elsewhere. `--against` places
the other run at equal examples seen, and refuses a run whose rival, under the same name, has another error: the two
were scored on different examples.

Once the run has ended, the state line is a verdict on the last evaluation:

- `Finished, ahead of nearest neighbour: 0.9% against 1.11%`, or `behind`, or `level with`;
- `Finished, look: overfitting. ...` when an alarm still stands;
- `Broke at step 417: ...` after a STOP alarm. The examples tab then keeps those of the last evaluation before the
  break, because a broken network gives the same answer to everything. The best error, and its step, stay beside it.

## The alarms

An alarm stands until an evaluation passes without it. The page colours the time it stood, on its own line of the alarms
tab and behind the curve it reads.

| State | Fires when | What to do |
|---|---|---|
| Stop | a loss, a gradient norm or an error is NaN or infinite | check the data of that batch; if it is clean, lower the rate |
| Stop | loss above 3 times its first value, after 5% of the steps | divide the learning rate by 10 |
| Look | no line for 60 s and for 10 times the longest wait so far | check that the process is alive |
| Look | validation error at a third of the rival's or below, or validation loss under half the training loss | look for the label, the future or duplicates in the inputs |
| Look | no new best validation loss for 5 evaluations while the training loss falls | keep the best checkpoint; add data or regularise |
| Look | mean loss of a tenth of the run within 2% of the tenth before, and above half its first value | check that labels match inputs, then change the rate |
| Look | learning rate under 1% of its peak before 80% of the steps | check the schedule's length and unit (steps or epochs) |
| Look | gradient norm above 10 times its median so far | check that batch; clip the gradient |
| Look | speed under half its median so far | check data loading and what else runs on the machine |
| Look | first loss more than 50% away from ln(classes) | check labels, input scale and the size of the last layer |

## How far to trust it

Measured by `scripts/bench.py` on a small network and scikit-learn's digits: thresholds tuned on development seeds, then
one run on fresh seeds (`scripts/bench.csv`).

- 20 healthy runs: 16 without any alarm, 4 with a false "overfitting", 0 with a false Stop.
- 20 sabotaged runs, 2 for each of 10 faults: 19 caught. The miss is a label leaked into the inputs.
- A fault that starts midway is named within a few percent of the run. A learning rate too low or shuffled labels take
  20% of the run, a rate 100 times too high 30%, 40 training examples 44%.
- The speed alarm follows the machine, so its count varies: a later rerun of the same seeds on a shared PC added one
  "half the usual speed" on a healthy run.

These counts are small and come from one kind of problem: read "Fine" as "none of these ten signs so far".

The verdict at the end was added after the bench and is outside its counts. It compares two figures on one validation
set: a gap of a few examples is noise.

Faults that raise no alarm:

- a leak shared with the rival (both look good), and any leak when no rival is given;
- a validation set that differs from real use, a wrong metric, or an error in the evaluation code itself;
- a few wrong labels, or a class that is always missed while the average looks fine: read the worst examples;
- a bad batch that the network happens to classify without loss.

The log holds the worst examples as they are: keep `runs/` out of git when the data is private.
