## What a good delivery holds

Data
- A script fetches the data from its source and checks the file's hash; a changed file is refused or fetched again, with a
  message; the licence is written.
- Columns, types, ranges, categories and missing values are declared once and checked on the training data and on every new
  batch; a bad batch is refused and the column named.
- Every input is known at the moment of the prediction. Write why, for the columns left out too.
- Train on the past, score on what comes later. Fit every step on the training part only. Read the final test once.

Model
- Before the first result, commit a file with the metric (it follows the decision to be taken) and the bar that decides
  success.
- Score a rule of thumb and a simple model on the same rows; keep the heavier model only if it beats them.
- Give an interval on the headline comparison and say what varies in it. Give results by segment and over time, with row
  counts, and name the weak segments in the README.
- Versions are locked. From an empty clone, one documented path gives back the reported numbers.

Delivery
- Each model is stored with the hash of its data, its code version, its settings and its scores.
- Training and daily scoring call the same feature function.
- A new model takes over only after a comparison with the one in use on the same recent rows; otherwise it is refused.
- Earlier models are kept, and one command goes back to the previous one.
- One command runs tests on the features, the data check and the whole path, and they fail when the code is broken.

Operation
- The regular run is one command, ready for a scheduler, that stops with a non-zero code and a plain message on failure. It
  is a batch unless somebody waits for the answer.
- Each prediction is stored with its time, its inputs and the model's version.
- Inputs are compared with the training data, and outcomes with the stored predictions when they arrive, each with a written
  threshold. Each alarm stays quiet on ordinary data and fires on spoiled data.
- Each alarm has one written first action that the reader can carry out.
- One command retrains, refuses a broken training file and goes through the comparison above; when to do it is written and
  rests on a measure of how the model ages.
- When the input is refused or the model is missing, the user receives a stated fallback, marked as such.

Paper
- One page says for whom, for what, unfit uses, data, results and known limits.
- Use the fewest tools, files and options that do this. Everything the README says of results and behaviour is so: check it
  by running it before you finish.

A project whose answer is used once needs the lines under Data, Model and Paper, and tests of its main steps.
