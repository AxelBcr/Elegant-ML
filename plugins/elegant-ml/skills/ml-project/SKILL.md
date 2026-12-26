---
name: ml-project
description: Carry a machine learning project from its data to a model that runs and is watched, with the fewest parts that do the job - a success bar committed before the first result, a data contract, features known at prediction time, a split like real use, a simple rival, a birth record per model, a gate before any replacement, a way back, alarms proven by sabotage, a retraining rule and a one-page card. Use whenever someone asks to build, deliver, deploy, productionise, monitor, retrain or take over a predictive model or a scoring pipeline, wants a dataset turned into something that runs every day, asks for MLOps practices, or asks whether an existing ML project is sound, even when they only say "train a model on this data".
---

# An ML project, from its data to its operation

Deliver the smallest project that a stranger can run, trust and repair. This page is complete: every step is here.

A fresh agent already writes clean code, a daily command and a clear README. In this plugin's trial
(`trials/ml-project/` in its repository) it then missed the same things again and again: a gate that let in a model
trained on shuffled outcomes, no trace of the data and code behind a model, no success bar before the results, tests that
stayed green when a feature was broken. Those are the lines to take slowly.

## 1. Size it

- **Answer used once** (a study, a memo): do Bar, Data, Model and Paper, with a test of the main steps. Build no service, no
  alarm, no model store.
- **Runs again without you**: do everything below.
- Add a part only when its need is there: a web API when somebody waits for the answer (otherwise a batch), a container
  when the model leaves this machine, a tracking server or an orchestrator when there are several models or teams. A
  folder of versions, a CSV or SQLite log and one command do the rest.

## 2. Bar: the first commit, before any result

Commit `BAR.md` alone, before any code has scored anything:

- the decision the model serves, who takes it and at what moment (the prediction time);
- the metric that follows from this decision, and the bar: the rival to beat, by how much, on which rows. "Undecided" is
  an allowed outcome;
- the split, and one line per column: known at prediction time or not, kept or left out, why. Columns that are parts of the
  answer or are filled in afterwards are out; read the data's own documentation to find them.

## 3. Data

- A script fetches the data, and the licence is written. The hash is checked **each time the raw file is read**, by
  training and evaluation as well as by the download: a changed file is refused or fetched again, with a message.
- One contract declares columns, types, ranges, categories and missing values (the codes such as -200 or 999 too). The
  same function checks the training data and every new batch, and names the column in its message, for a wrong type too.
- Train on the past, score on what comes later. Fit every step on the training part. Features, settings, thresholds, fallback
  and the final choice of model come from validation rows; the final test is read once, at the end, and changes nothing.

## 4. Model

- Score three things on the same rows: a rule of thumb, a simple model (linear or a law of the domain), and the heavier
  candidate. Keep the heavier one only if it beats the others beyond noise on validation. A rule that wins is a fine
  delivery.
- Put in `results/`: the headline comparison with its interval and what varies in it; results by segment that matters to
  the user, with row counts; results over time. Name the weak segments in the README.
- Measure ageing: train once, then score month after month (or week after week) without retraining. That table decides
  how often to retrain.

## 5. Delivery

- **Birth record.** Beside each model file: hash of its data, code commit, settings, scores.
- **One feature function**, called by training, evaluation and the daily run.
- **Gate.** A candidate and the model in use are scored on the same recent rows that neither has seen. The candidate takes
  over only if it beats the rule of thumb and does at least as well as the model in use. Too few rows to tell: the model in
  use stays, and the message says so. No path goes around the gate, the first scheduled retraining included.
- **Way back.** Versions are kept; one command returns to the previous one and gives its predictions back.
- Versions locked (`uv.lock`). From an empty clone, one documented path gives the reported numbers.

## 6. Operation

- **One command per run**, ready for a scheduler: contract, features, predictions, log, alarms. On failure: non-zero code and
  a message that says what is missing. Run twice on the same day, it stores the same rows once.
- **Log** every prediction with its time, its inputs and the model's version.
- **Inputs watched**: each batch against the training data, column by column, missing values included. Find the window and
  the threshold by replaying past batches: at most one false alarm in ten. Under a few hundred rows, distances such as PSI
  alarm almost every day: pool batches.
- **Outcomes watched**: joined with the stored predictions when they arrive, with a measure that notices shuffled outcomes
  (ranking or error, since a rate alone does not), and a written threshold.
- **Each alarm has one first action** in the README, with the command to type. An input alarm says "look"; a refused batch
  or a drop in outcomes says "act".
- **Retraining** is one command: contract, training, gate. When to run it is written and rests on the ageing table.
- **Bad day**: input refused or model missing, the user still receives a stated fallback, marked as such.

## 7. Paper

- One page, `CARD.md`: for whom, for what, unfit uses, data, results, known limits.
- README: how to run it, what each message means and what to do, how good it is and how sure you are.

## 8. Break it, then deliver

Clone your last commit into an empty folder and do each line there. Fix what does not react as written, and keep the
lines that a test can hold as tests.

| Break this | It must |
|---|---|
| one byte of the raw file | be refused or fetched again, at training too |
| a batch: a column renamed; an impossible number; text where a number goes; an unknown category | be refused, column named |
| a feature: change a lag, swap two columns, multiply one by ten, one at a time | turn at least one test red each time |
| training outcomes shuffled, then retrain | be refused by the gate, model in use unchanged |
| a corrupted training file, then retrain | be refused, model in use unchanged |
| change the model, go back, score again | give the first predictions |
| one input times 1.5 over one window | raise the input alarm, with its name |
| outcomes shuffled over one window | raise the outcome alarm |
| ten ordinary past windows | stay quiet, one alarm at most |
| the daily command twice; without its input; without its model | same rows once; message, non-zero code, fallback |
| the README's five main claims | be true when you run them |

Then remove what nothing uses: files, options, dependencies. The delivery is the last commit.
