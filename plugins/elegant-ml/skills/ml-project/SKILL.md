---
name: ml-project
description: Carry a machine learning project from its data to a model that runs and is watched, with the fewest parts that do the job - a success bar committed before the first result, a data contract, features known at prediction time, a split like real use, a simple rival, a birth record per model, a gate before any replacement, a way back, alarms proven by sabotage, a retraining rule and a one-page card. Use whenever someone asks to build, deliver, deploy, productionise, monitor, retrain or take over a predictive model or a scoring pipeline, wants a dataset turned into something that runs every day, asks for MLOps practices, or asks whether an existing ML project is sound, even when they only say "train a model on this data".
---

# An ML project, from its data to its operation

Deliver the smallest project that a stranger can run, trust and repair. This page is complete: every step is here.

Take four lines slowly, because agents miss them most: the bar before the results, the birth record of each model, the
gate that refuses a model trained on shuffled outcomes, the tests that turn red when a feature breaks.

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
- the metric that follows from this decision, and the bar: the rival to beat, by how much, on which rows, with which
  interval. "Undecided" is an allowed outcome;
- the split, and one line per column: known at prediction time or not, kept or left out, why. Columns that are parts of the
  answer or are filled in afterwards are out; read the data's own documentation to find them.

## 3. Data

- A script fetches the data, and the README names the licence. Training, evaluation and the regular run check the hash of
  the file they read, raw or cleaned: a changed file is refused or fetched again, with a message.
- One contract declares columns, types, ranges, categories and missing values (codes such as -200 or 999 too). The same
  function checks the training data and every new batch, and names the column in its message, for a wrong type too.
- Train on the past, score on what comes later. Fit every step on the training part. Features, settings, the choice of model,
  the fallback and **the alarm thresholds** come from validation rows. Commit them, then read the final test once: nothing
  changes after it, a replay over the test rows included. If the test contradicts a choice, keep the choice and say so
  beside the headline.

## 4. Model

- Score three things on the same rows: a rule of thumb, a simple model (linear or a law of the domain), and the heavier
  candidate. Give the rule of thumb its best setting on validation first: a gain over a badly set rule says little. Keep
  the heavier one only if it beats the others beyond noise on validation. A rule that wins is a fine delivery.
- Put in `results/`: the headline comparison with its interval and what varies in it; results by segment that matters to
  the user and over time, both with row counts. Name the weak segments in the README.
- Measure ageing on validation rows: train once, then score month after month (or week after week) without retraining.
  That table decides how often to retrain.

## 5. Delivery

- **Birth record.** Beside each model file: hash of its data, code commit (marked when files differ from it), settings,
  scores.
- **One feature function**, called by training, evaluation and the regular run. Its test holds a small table written by
  hand, with the expected value of every feature.
- **Gate.** Score the candidate, the model in use and the rule of thumb on the same recent rows, later than everything the
  first two were trained or judged on. The candidate takes over only if it beats the rule of thumb and does at least as
  well as the model in use. Too few rows to tell: the model in use stays, and the message says so. No path goes around
  the gate, the first scheduled retraining included.
- **Way back.** Versions are kept; one command returns to the previous one and gives its predictions back.
- Versions locked (`uv.lock`). From an empty clone, one documented path gives the reported numbers.

## 6. Operation

- **One command per run**, ready for a scheduler: contract, features, predictions, log, alarms. On failure: non-zero code and
  a message that says what is missing. Run twice on the same day, it stores the same rows once; a second run that fails
  keeps the good output of the first. A future date is refused, and a wrong past batch can be corrected.
- **Replay.** One command plays past days through the regular run, in a folder of its own. Its score equals the
  evaluation's.
- **Log** every prediction with the time it was made, its inputs and the model's version.
- **Inputs watched**: each batch against the training data, column by column, missing values included, on averages or
  distributions, since a range check lets a column times 1.5 through. Find window and threshold on past validation
  windows that you have listed as ordinary: at most one false alarm in ten. Under a few hundred rows, distances such as PSI
  alarm almost every day: pool batches. Where inputs must add up with yesterday's (a stock, a balance), check the sum.
- **Outcomes watched**: joined with the stored predictions when they arrive, with a measure that notices shuffled outcomes
  (ranking or error, since a rate or a total stays the same), a written threshold, and a window long enough to notice nine
  shuffles in ten.
- **Each alarm has one first action** in the README, with the command to type. An input alarm says "look"; a refused batch
  or a drop in outcomes says "act".
- **Retraining** is one command: contract, training, gate. When to run it is written and rests on the ageing table.
- **Bad day**: input refused or model missing, the user still receives a stated fallback, marked as such.

## 7. Paper

- One page, `CARD.md`: for whom, for what, unfit uses, data, results, known limits.
- README: how to run it, what each message means and what to do, how good it is and how sure you are.

## 8. Break it, then deliver

Remove what nothing uses: files, options, dependencies. Commit, clone that commit into an empty folder and do each line
there. Fix what does not react as written, and keep the lines that a test can hold as tests.

| Break this | It must |
|---|---|
| one byte of each data file on disk, raw and cleaned | be refused or fetched again, by training and by the regular run |
| a batch: a column renamed; an impossible number; text where a number goes; an unknown category | be refused, column named |
| each line of the feature function in turn: a lag shifted, a column swapped, a value times ten or set to zero | turn at least one test red each time |
| training outcomes shuffled, then retrain, five different draws | be refused by the gate each time; model in use, its record and its expected rates unchanged |
| a corrupted training file (impossible number, unknown category), then retrain | be refused, model in use unchanged |
| change the model, go back, score again | give the first predictions |
| one input times 1.5 over one window, in two seasons | raise the input alarm, with its name |
| outcomes shuffled over one window, ten different draws | raise the outcome alarm at least nine times |
| ten ordinary past windows | stay quiet, one alarm at most |
| the regular command twice; without its input; without its model | same rows once; message, non-zero code, fallback |
| a run dated next year; a good run, then the same day with a bad batch | the next day still works; the good output stays |
| the README's five main claims | be true when you run them |

The delivery is the last commit.
