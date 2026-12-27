"""Judge a training in the browser while it runs: is it good, who is missed, what limits it, can the score be trusted?
One file, Python 3.10 or later, numpy in the training process only: copy it into any project.

In the training code, for a classifier (without `classes`, the answers are numbers and the error is the mean distance):
    run = Run("runs/a.jsonl", y_val, classes=["cat", "dog"], about="Tells cats from dogs", steps=2000,
              rival=("nearest neighbour", answers_of_the_rival), show=lambda i: png(images_val[i]))
    run.check(x, y, x_val)                                     # once: can the validation score be trusted?
    run.step(loss=loss, grad_norm=norm, lr=rate, examples=seen)   # at every step, tree or round; other names are drawn too
    run.eval(probabilities_val, train=(probabilities, y))      # at every evaluation, about 20 times
    run.end()

In a terminal:
    python watch.py runs/a.jsonl [--against runs/b.jsonl]   the live page
    python watch.py runs/a.jsonl --save a.html              the same page as one file, data inside
    python watch.py runs/a.jsonl --check                    state and alarms; exit 1 when a STOP alarm stands
"""

import argparse
import base64
import json
import math
import struct
import sys
import time
import webbrowser
import zlib
from bisect import bisect_right, insort
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import accumulate, pairwise
from pathlib import Path
from statistics import median


class Run:
    """Appends one JSON line per event. A file used twice keeps both runs; the page shows the last one."""

    def __init__(
        self, path, truth=None, *, name=None, about=None, steps=None, unit="step", classes=None, rival=None, groups=None,
        show=None, guides=None,
    ):
        """truth: the answers of the validation examples, whole numbers that `classes` names, or measures.
        rival: (name, its answers on the same examples), or (name, its error).
        groups: a name for each validation example (region, device...), beside its class.
        show: the picture (see `png`) or the text of validation example i. guides: a level to draw on a curve, by its name.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8")
        if self.file.tell():
            self.file.write("\n")  # closes a line cut by a crash
        self.n = 0
        self.clock = time.time() - time.perf_counter()  # time.time() alone moves by 16 ms jumps on Windows
        self.truth, self.classes, self.show, self.seen, self.best = truth, classes and list(map(str, classes)), show, set(), None
        self.rows, self.rival = [], None
        if rival:
            rival, answers = rival
            if isinstance(answers, (int, float)):
                rival = {"name": rival, "error": as_json(answers)}
            else:
                self.rival = answers
                rival = {"name": rival, "error": as_json(misses(truth, answers, self.classes).mean())}
        if self.classes:
            self.rows += [(label, truth == k) for k, label in enumerate(self.classes)]
        if groups is not None:
            self.rows += [(str(group), groups == group) for group in sorted(set(groups))]
        self._write(
            "start", run=name or path.stem, about=about, steps=steps, unit=unit, classes=self.classes, rival=rival,
            count=None if truth is None else len(truth), guides=guides,
        )

    def check(self, x, y, x_val, names=None, units=None):
        """Copies of validation examples in the training data, the column that tells most of the answer, shared units.

        names: of the columns. units: (training, validation), who or what each row comes from (patient, shop...).
        """
        shared = None
        if units is not None:
            known = set(units[0])
            shared = sum(unit in known for unit in units[1]) / len(units[1])
        self._write(
            "check", trained=len(y), copies=copies(x, x_val), column=column(x, y, self.classes, names), shared=shared
        )

    def step(self, **numbers):
        self.n += 1
        self._write("step", step=self.n, **{key: as_json(value) for key, value in numbers.items()})

    def eval(self, scores=None, train=None, **numbers):
        """scores: a probability per class, or the answers, on the validation examples. train: (scores, answers) on training ones."""
        fields = {}
        if scores is not None:
            fields = self._judge(scores)
        if train is not None and finite_all(train[0]):
            numbers["train_error"] = misses(train[1], train[0], self.classes).mean()
            if train[0].ndim == 2:
                numbers["train_loss"] = losses(train[1], train[0]).mean()
        self._write("eval", step=self.n, **{key: as_json(value) for key, value in numbers.items()}, **fields)

    def _judge(self, scores):
        if not finite_all(scores):
            return {"val_error": "nan"}
        missed = misses(self.truth, scores, self.classes)
        fields = {"val_error": as_json(missed.mean())}
        cost, said, sure, doubtful = missed, scores, None, None
        if scores.ndim == 2:
            cost, said, sure = losses(self.truth, scores), scores.argmax(1), scores.max(1)
            fields["val_loss"] = as_json(cost.mean())
        if self.best is None or missed.mean() < self.best.mean():
            self.best = missed
        fields["worse"] = gap(missed, self.best)
        rival = None
        if self.rival is not None:
            rival = self.rival.argmax(1) if self.rival.ndim == 2 else self.rival
            rival_missed = misses(self.truth, self.rival, self.classes)
            fields["gap"] = gap(missed, rival_missed)
            if sure is not None:
                doubtful = ((missed > 0) & (rival == said) & (sure > 0.9)).nonzero()[0]
        if sure is not None:
            fields["sure"] = [as_json(sure.mean())]
        fields["rows"] = [
            [
                row, as_json(missed[of].mean()), int(of.sum()), low(missed[of], self.classes), as_json(missed[~of].mean()),
                None if rival is None else as_json(rival_missed[of].mean()),
                self._taken_for(said[of & (missed > 0)]) if self.classes and k < len(self.classes) else None,
            ]
            for k, (row, of) in enumerate(self.rows)
            if of.any() and not of.all()
        ]
        # the 12 worst of all, then the 4 worst of each row and of the doubtful labels, for the lists of the page
        order = (-cost).argsort(kind="stable")
        order = order[missed[order] > 0]
        chosen = dict.fromkeys(int(i) for i in order[:12])
        for _, of in self.rows:
            chosen |= dict.fromkeys(int(i) for i in order[of[order]][:4])
        if doubtful is not None:
            read_again = [int(i) for i in doubtful[(-cost[doubtful]).argsort(kind="stable")][:4]]
            chosen |= dict.fromkeys(read_again)
            fields["doubtful"] = [len(doubtful), read_again]
        word = (lambda value: self.classes[int(value)]) if self.classes else (lambda value: shown(float(value)))
        for i in chosen.keys() - self.seen:
            self.seen.add(i)
            self._write(
                "example", id=i, look=str(self.show(i)) if self.show else f"{i}", truth=word(self.truth[i]),
                rows=[row for row, of in self.rows if of[i]], rival=None if rival is None else word(rival[i]),
            )
        fields["worst"] = [[i, word(said[i]), None if sure is None else round(float(sure[i]), 3)] for i in chosen]
        return fields

    def _taken_for(self, wrong):
        """The class most often said by mistake, and how many times."""
        said = wrong.tolist()
        return [self.classes[k := max(set(said), key=said.count)], said.count(k)] if said else None

    def end(self):
        self._write("end", step=self.n)
        self.file.close()

    def _write(self, event, **fields):
        line = {"event": event, "time": round(self.clock + time.perf_counter(), 6), **fields}
        self.file.write(json.dumps(line, default=lambda scalar: scalar.item()) + "\n")
        self.file.flush()


# Measures: these run in the training process, on its numpy arrays.


def finite_all(values):
    import numpy as np

    return bool(np.isfinite(values).all())


def misses(truth, scores, classes):
    """For each example, 1 when the class is wrong and 0 when it is right; without classes, the distance to the answer."""
    if classes:
        return ((scores.argmax(1) if scores.ndim == 2 else scores) != truth).astype(float)
    return abs(scores - truth).astype(float)


def losses(truth, scores):
    import numpy as np

    return -np.log(np.maximum(scores[np.arange(len(truth)), truth], 1e-12))


def gap(ours, theirs):
    """The mean difference on the same examples, and the half-width of its noise: 2 standard errors."""
    difference = ours - theirs
    return [as_json(difference.mean()), as_json(2 * difference.std() / len(difference) ** 0.5)]


def low(missed, classes):
    """What the error of these examples exceeds, 99.9 % sure: Wilson's bound for a share, 3 standard errors for a distance."""
    mean, n, z = missed.mean(), len(missed), 3
    if not classes:
        return as_json(mean - z * missed.std() / n**0.5)
    middle, half = mean + z * z / (2 * n), z * (mean * (1 - mean) / n + z * z / (4 * n * n)) ** 0.5
    return as_json((middle - half) / (1 + z * z / n))


def copies(x, x_val, most=500):
    """The share of validation examples far nearer to a training example than training examples are to each other."""
    import numpy as np

    pick = np.random.default_rng(0).choice
    x, x_val = (np.asarray(each, float).reshape(len(each), -1) for each in (x, x_val))
    middle, spread = x.mean(0), x.std(0)
    if spread.max() < 5 * np.median(spread):
        spread = np.ones(1)  # one unit for all columns, as in pictures: a pixel that hardly moves must stay small
    x, x_val = ((each - middle) / np.where(spread > 0, spread, 1) for each in (x, x_val))

    def nearest(some, skip=None):
        found = np.full(len(some), np.inf)
        for start in range(0, len(x), 4096):
            block = x[start : start + 4096]
            square = (some**2).sum(1)[:, None] + (block**2).sum(1) - 2 * some @ block.T
            if skip is not None:
                inside = (skip >= start) & (skip < start + len(block))
                square[inside, skip[inside] - start] = np.inf
            found = np.minimum(found, square.min(1))
        return np.sqrt(np.maximum(found, 0))

    own = pick(len(x), min(most, len(x)), replace=False)
    usual = float(np.median(nearest(x[own], own)))
    if usual < 1e-6:
        return None  # rows repeat in this data: a copy proves nothing
    some = x_val if len(x_val) <= most else x_val[pick(len(x_val), most, replace=False)]
    return float((nearest(some) < 0.4 * usual).mean())


def column(x, y, classes, names=None, most=2000):
    """The column that tells most of the answer alone, as [name, how well it ranks the answer: 0.5 by chance, 1 always]."""
    import numpy as np

    rows = np.random.default_rng(0).choice(len(y), min(most, len(y)), replace=False)
    x, y = np.asarray(x, float).reshape(len(x), -1)[rows][:, :most], np.asarray(y)[rows]

    def ranks(values):
        _, place, count = np.unique(values, return_inverse=True, return_counts=True)
        return (count.cumsum() - (count - 1) / 2)[place]

    tables = np.array([ranks(values) for values in x.T])
    if classes:
        score = np.zeros(len(tables))
        for k in np.unique(y):
            of, m = y == k, int((y == k).sum())
            if 20 <= m < len(y):
                area = (tables[:, of].sum(1) - m * (m + 1) / 2) / (m * (len(y) - m))
                score = np.maximum(score, np.maximum(area, 1 - area))
    else:
        flat = tables.std(1) == 0
        score = 0.5 + 0.5 * abs(np.corrcoef(np.vstack([ranks(y), tables + flat[:, None] * np.arange(len(y)) % 2]))[0, 1:])
        score[flat] = 0.5
    best = int(score.argmax())
    return [str(names[best]) if names is not None else f"{best + 1}", float(score[best])]


def as_json(value):
    """A float, or "nan", "inf", "-inf": JSON has no such numbers. Takes numpy and torch scalars too."""
    value = float(value)
    return value if math.isfinite(value) else str(value)


def png(rows):
    """The `image` of a worst example, from rows of grey values between 0 (black) and 255 (white)."""

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    pixels = b"".join(b"\0" + bytes(int(value) for value in row) for row in rows)
    header = struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 0, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode()


# Reading the log: standard library only.


def number(value):
    known = isinstance(value, (int, float)) or value in ("nan", "inf", "-inf")
    return float(value) if known else None


def finite(value):
    value = number(value)
    return value if value is not None and math.isfinite(value) else None


LISTS = ("gap", "worse", "doubtful", "sure", "rows", "worst")  # the fields of an evaluation that are lists, and stay as they are


def read(path):
    """The last run of a log: {"start", "check", "steps", "evals", "examples", "ended", "now"}. Broken lines are skipped."""
    log = {"now": time.time()} | nothing({})
    last = {"step": 0, "time": 0.0}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
            kind = event.pop("event")
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if kind == "start":
            log |= nothing(event)
            last = {"step": 0, "time": finite(event.get("time")) or 0.0}
        elif kind in ("step", "eval"):
            lists = {key: event.pop(key) for key in LISTS if isinstance(event.get(key), list)}
            numbers = {key: value for key in event if (value := number(event[key])) is not None}
            if not math.isfinite(numbers.get("step", 0) + numbers.get("time", 0)):
                continue
            event = last | numbers | lists
            last = {"step": event["step"], "time": event["time"]}
            log["steps" if kind == "step" else "evals"].append(event)
        elif kind == "check":
            log["check"] = event
        elif kind == "example":
            log["examples"][event.get("id")] = event
        elif kind == "end":
            log["ended"] = True
    return log


def nothing(start):
    return {"start": start, "check": {}, "steps": [], "evals": [], "examples": {}, "ended": False}


def series(log, name):
    """The finite values of one field, as (step, value)."""
    return [(e["step"], e[name]) for e in log["steps"] + log["evals"] if name in e and math.isfinite(e[name])]


def total(log):
    """The planned number of steps, or the steps seen so far when no plan was given."""
    return finite(log["start"].get("steps")) or (log["steps"][-1]["step"] if log["steps"] else 0)


def rival(log):
    """The rival as (name, error), or None."""
    given = log["start"].get("rival")
    if isinstance(given, dict) and (error := finite(given.get("error"))) is not None:
        return str(given.get("name", "rival")), error


def speeds(log):
    """Examples per second as (step, median over the last 20 steps); the pauses for evaluation are left out."""
    pauses = {e["step"] for e in log["evals"]}
    rates = [
        (b["step"], (b["examples"] - a["examples"]) / (b["time"] - a["time"]))
        for a, b in pairwise(e for e in log["steps"] if "examples" in e)
        if a["step"] not in pauses and b["time"] > a["time"]
    ]
    return [(step, median(r for _, r in rates[max(0, i - 19) : i + 1])) for i, (step, _) in enumerate(rates)]


# Alarms: each rule takes the log and returns the steps where its condition holds.


def not_finite(log):
    fields = ("loss", "grad_norm", "train_loss", "val_loss", "val_error")
    events = log["steps"] + log["evals"]
    return sorted(e["step"] for e in events if not all(math.isfinite(e[f]) for f in fields if f in e))


def loss_grew(log):
    points = series(log, "loss")
    if not points or points[0][1] <= 0:
        return []
    return [step for step, loss in points if step > 0.05 * total(log) and loss > 3 * points[0][1]]


def odd_start(log):
    classes, points = len(log["start"].get("classes") or ()), series(log, "loss")
    if classes < 2 or not points:
        return []
    step, loss = points[0]
    return [step] if abs(loss / math.log(classes) - 1) > 0.5 else []


def beyond_median(points, condition):
    """The steps whose value meets condition(value, median of all earlier values), from the 21st value on."""
    ordered, hits = [], []
    for step, value in points:
        if len(ordered) >= 20 and condition(value, ordered[len(ordered) // 2]):
            hits.append(step)
        insort(ordered, value)
    return hits


def gradient_jump(log):
    return beyond_median(series(log, "grad_norm"), lambda norm, usual: norm > 10 * usual)


def overfitting(log):
    """Beyond the noise, more examples are wrong than at the best evaluation, twice in a row."""
    worse = [e["step"] if "worse" in e and e["worse"][0] > 1.5 * e["worse"][1] else None for e in log["evals"]]
    return [now for before, now in pairwise(worse) if before and now]


def overconfident(log):
    """The validation loss climbs well above its best while the answers hold: the model is wrong with more and more aplomb."""
    best, hits = math.inf, []
    for step, loss in series(log, "val_loss"):
        best = min(best, loss)
        if loss > 1.5 * best:
            hits.append(step)
    return hits


def missed_group(log):
    """One class or group is missed over twice as often as the rest, 99.9 % sure, twice in a row after 30 % of the run."""
    out = [(e["step"], {row[0] for row in e.get("rows", ()) if stands_out(log, row)}) for e in log["evals"]]
    return [now for (_, before), (now, still) in pairwise(out) if before & still and now >= 0.3 * total(log)]


def stands_out(log, row):
    _, _, count, at_least, rest = row[:5]
    return count >= 20 and at_least > 2 * rest + (0.05 if log["start"].get("classes") else 0)


def always(log, condition):
    """A fault of the data stands from the first step to the last."""
    return [0, *(e["step"] for e in log["evals"])] if condition else []


def copied(log):
    return always(log, (log["check"].get("copies") or 0) > 0.05)


def shared_units(log):
    return always(log, (log["check"].get("shared") or 0) > 0)


def telling_column(log):
    return always(log, (log["check"].get("column") or ["", 0])[1] > 0.995)


def no_progress(log):
    """The mean loss of the last tenth of the plan against the tenth before, while the loss is still high."""
    points, window = series(log, "loss"), int(0.1 * total(log))
    if window < 1 or not points:
        return []
    sums = [0, *accumulate(loss for _, loss in points)]
    hits = []
    for i in range(2 * window, len(points) + 1):
        before, now = sums[i - window] - sums[i - 2 * window], sums[i] - sums[i - window]
        if now > 0.98 * before and now / window > 0.5 * points[0][1]:
            hits.append(points[i - 1][0])
    return hits


def rate_collapsed(log):
    points = series(log, "lr")
    peaks = accumulate((lr for _, lr in points), max)
    return [step for (step, lr), peak in zip(points, peaks) if lr < 0.01 * peak and step < 0.8 * total(log)]


def slower(log):
    return beyond_median(speeds(log), lambda speed, usual: speed < 0.5 * usual)


def too_good(log):
    level = rival(log)
    return [
        e["step"]
        for e in log["evals"]
        if (level and e.get("val_error", math.inf) <= level[1] / 3)
        or e.get("val_loss", math.inf) < 0.5 * e.get("train_loss", -math.inf)
    ]


def silent(log):
    """No line for a minute and for ten times the longest wait so far: the process may be dead."""
    times = [log["start"].get("time", 0.0), *sorted(e["time"] for e in log["steps"] + log["evals"])]
    longest = max((b - a for a, b in pairwise(times)), default=0)
    if log["ended"] or log["now"] - times[-1] < max(60, 10 * longest):
        return []
    return [log["steps"][-1]["step"] if log["steps"] else 0]


# (level, rule, tab of the page where it is seen, name, action), the most urgent first. The page holds the French.
ALARMS = [
    ("Stop", not_finite, "engine", "NaN or infinite", "Check the data of that batch"),
    ("Stop", loss_grew, "engine", "exploding loss", "Divide the learning rate by 10"),
    ("Look", silent, "engine", "no news", "Check that the training process is alive"),
    ("Look", copied, "trust", "copies in validation", "Split again, copies on one side"),
    ("Look", shared_units, "trust", "same units on both sides", "Split again, each unit on one side"),
    ("Look", telling_column, "trust", "a column gives the answer", "Ask when that column is filled in"),
    ("Look", too_good, "trust", "too good", "Look for the answer in the inputs"),
    ("Look", no_progress, "engine", "no progress", "Check the labels, then change the rate"),
    ("Look", overfitting, "verdict", "overfitting", "Keep the best checkpoint, add data"),
    ("Look", missed_group, "missed", "a group is missed", "Open its examples, collect more like them"),
    ("Look", overconfident, "engine", "too sure of itself", "Divide the scores by a number fitted on validation"),
    ("Look", rate_collapsed, "engine", "rate at zero too early", "Check the schedule's length"),
    ("Look", gradient_jump, "engine", "gradient jump", "Check that batch, clip the gradient"),
    ("Look", slower, "engine", "half the usual speed", "Check data loading and the machine"),
    ("Look", odd_start, "engine", "odd first loss", "Check labels, input scale, last layer"),
]


def alarms(log):
    """Every alarm that fired, with the stretches [from, to] where it stands, the ones still standing first."""
    checks = [e["step"] for e in log["evals"]]
    found = []
    for level, rule, tab, name, action in ALARMS:
        if hits := rule(log):
            spans = stretches(hits, checks)
            alarm = {"level": level, "rule": rule.__name__, "tab": tab, "name": name, "action": action}
            found.append(alarm | {"step": hits[0], "stands": spans[-1][1] is None, "stretches": spans})
    return sorted(found, key=lambda alarm: not alarm["stands"])


def stretches(hits, checks):
    """An alarm stands from a hit to the next evaluation without one; `to` is None while there is none."""
    found = []
    for hit in hits:
        after = bisect_right(checks, hit)
        end = checks[after] if after < len(checks) else None
        if found and (found[-1][1] is None or hit <= found[-1][1]):
            found[-1][1] = end
        else:
            found.append([hit, end])
    return found


def blocks(alarm):
    """Alarms that leave the score without meaning: they come before any verdict."""
    return alarm["level"] == "Stop" or alarm["tab"] == "trust" or alarm["rule"] == "silent"


def state(log, found):
    """The level and the words of --check: a standing alarm that blocks, else the verdict once the run has ended."""
    standing = sorted((alarm for alarm in found if alarm["stands"]), key=lambda alarm: not blocks(alarm))
    if not standing:
        return verdict(log) if log["ended"] else ("Fine", "Fine")
    alarm = standing[0]
    level, advice = alarm["level"], f"{alarm['name']}. {alarm['action']}"
    if level == "Stop" and over(log):
        return level, f"Broke at {unit(log)} {alarm['stretches'][-1][0]:,.0f}: {advice}"
    if alarm["tab"] == "trust":
        return level, f"Do not trust this score: {advice}"
    if log["ended"] and not blocks(alarm):
        return level, f"{verdict(log)[1]}. One reserve: {advice}"
    return level, f"{level}: {advice}"


def verdict(log):
    errors, bar, percent = series(log, "val_error"), rival(log), bool(log["start"].get("classes"))
    if not errors:
        return "ink", "Finished"
    error = errors[-1][1]
    if not bar:
        return "ink", f"Finished: {shown(error, percent)} error, no rival given"
    # compared as the page shows them, to a tenth of a point
    difference, noise = (round(v, 3 if percent else 9) for v in log["evals"][-1].get("gap") or (error - bar[1], 0))
    level, place = ("Fine", "ahead of") if difference < 0 else ("Look", "behind")
    if abs(difference) <= noise:
        level, place = "ink", "too close to"
    return level, f"Finished, {place} {bar[0]}: {shown(error, percent)} against {shown(bar[1], percent)}"


def unit(log):
    return str(log["start"].get("unit") or "step")


def next_trial(e):
    """What an evaluation says to try first: "data" when validation adds over half of the error, else "fit" the training better."""
    if not {"train_error", "val_error"} <= e.keys() or not math.isfinite(e["train_error"] + e["val_error"]):
        return None
    return "data" if e["train_error"] <= 0.5 * e["val_error"] else "fit"


def over(log):
    return log["ended"] or bool(silent(log))


def shown(value, percent=False):
    """A number as the English page writes it: 3.06% or 0.0121."""
    if percent:  # the small term rounds a tie upwards, as JavaScript does
        return f"{100 * value + 1e-9:.{2 if value < 0.1 else 1}f}".rstrip("0").rstrip(".") + "%"
    return f"{float(f'{value:.3g}'):,g}"


def duration(seconds):
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02} min"


def progress(log):
    """How far the run is: (last step, planned steps or None, seconds so far, seconds left or None)."""
    events = log["steps"] + log["evals"]
    first = log["start"].get("time") or min((e["time"] for e in events), default=0)
    step = int(max((e["step"] for e in events), default=0))
    elapsed = max((e["time"] for e in events), default=first) - first
    planned = finite(log["start"].get("steps"))
    left = elapsed / step * max(0, planned - step) if planned and step and not over(log) else None
    return step, planned, elapsed, left


def group_words(log):
    rows = next((e["rows"] for e in reversed(log["evals"]) if any(stands_out(log, r) for r in e.get("rows", ()))), [])
    percent = bool(log["start"].get("classes"))
    return "; ".join(
        f"{r[0]}: {shown(r[1], percent)} on {r[2]:,}, {shown(r[4], percent)} elsewhere" for r in rows if stands_out(log, r)
    )


DETAILS = {
    "copied": lambda log: f"{shown(log['check']['copies'], True)} of the validation examples",
    "shared_units": lambda log: f"{shown(log['check']['shared'], True)} of the validation examples",
    "telling_column": lambda log: f"{log['check']['column'][0]} ranks it right {shown(log['check']['column'][1], True)} of the time",
    "missed_group": group_words,
}
TRIALS = {
    "data": "more data, or a simpler model: most of the error appears in validation",
    "fit": "a larger model or more steps: most of the error is already there in training",
}


def report(log):
    """What --check prints, and whether a STOP alarm stands."""
    found = alarms(log)
    level, words = state(log, found)
    step, planned, elapsed, left = progress(log)
    parts = [f"{unit(log)} {step:,}" + (f" of {planned:,.0f}" if planned else ""), duration(elapsed)]
    if left is not None:
        parts.append(f"{duration(left)} left")
    if errors := series(log, "val_error"):
        at, error = min(errors, key=lambda point: point[1])
        parts.append(f"best error {shown(error, bool(log['start'].get('classes')))} at {unit(log)} {at:,.0f}")
    lines = [f"{words} ({', '.join(parts)})"]
    for i, alarm in enumerate(found):
        last = f"{unit(log)} {alarm['stretches'][-1][0]:,.0f}"
        moment = f"since {last}" if alarm["stands"] else f"at {last}, passed"
        if alarm["rule"] in DETAILS:
            moment = DETAILS[alarm["rule"]](log)
        in_the_state_line = i == 0 and alarm["stands"]
        lines.append(f"  {alarm['level']}: {alarm['name']}, {moment}" + ("" if in_the_state_line else f". {alarm['action']}"))
    if not any(alarm["stands"] and blocks(alarm) for alarm in found) and log["evals"] and (trial := next_trial(log["evals"][-1])):
        lines.append(f"  To try first: {TRIALS[trial]}")
    if not log["check"]:
        lines.append("  Not checked: copies and columns that give the answer (call run.check)")
    return "\n".join(lines), level == "Stop"


def view(log, other=None):
    """All the page needs, as plain JSON: curves are (step, value), and the page shows any step of the run."""
    step, planned, _, left = progress(log)
    start, events = log["start"], sorted(log["steps"] + log["evals"], key=lambda e: e["time"])
    origin = finite(start.get("time")) or (events[0]["time"] if events else 0)
    names = dict.fromkeys(("val_error", "train_error", "val_loss", "train_loss", "loss", "grad_norm", "lr"))
    names |= dict.fromkeys(key for e in events for key in e if key not in ("step", "time", "examples", *LISTS))
    curves = {name: [(e["step"], e[name]) for e in events if name in e] for name in names} | {"speed": speeds(log)}
    ghost = {"name": str(other["start"].get("run", "earlier run")), "val_error": beside(log, other)} if other else None
    found = {alarm["rule"]: alarm["stretches"] for alarm in alarms(log)}
    judged = [e for e in log["evals"] if "rows" in e]
    judged = judged[:: -(math.ceil(len(judged) / 60) or 1)][::-1]  # the last evaluation is always kept
    ids = {w[0] for e in judged for w in e.get("worst", ())}
    return {
        "name": str(start.get("run", "training")),
        "about": str(start.get("about") or ""),
        "unit": unit(log),
        "step": step,
        "planned": planned,
        "end": max([1, step, planned or 0] + [at for at, _ in (ghost or {"val_error": []})["val_error"]]),
        "left": left,
        "over": over(log),
        "percent": bool(start.get("classes")),
        "classes": start.get("classes") or [],
        "count": start.get("count"),
        "rival": rival(log),
        "guides": start.get("guides") or {},
        "alarms": [
            (alarm := {"level": level, "rule": rule.__name__, "tab": tab, "name": name, "action": action})
            | {"blocks": blocks(alarm), "stands": found.get(rule.__name__, [])}
            for level, rule, tab, name, action in ALARMS
        ],
        "curves": {name: thin(points) for name, points in curves.items()},
        "clock": thin([(e["step"], e["time"] - origin) for e in events]),
        "check": log["check"],
        "evals": [
            {"step": e["step"], "gap": e.get("gap"), "doubtful": e.get("doubtful"), "sure": e.get("sure"), "next": next_trial(e), "worst": e.get("worst", [])}
            | {"rows": [[*r[:3], stands_out(log, r) and e["step"] >= 0.3 * total(log), r[4], *r[5:]] for r in e["rows"]]}
            for e in judged
        ],
        "examples": {
            i: {key: e.get(key) for key in ("look", "truth", "rows", "rival")} for i, e in log["examples"].items() if i in ids
        },
        "ghost": ghost,
    }


def beside(log, other):
    """The validation error of another run, at the step where this one has seen as many examples."""

    def pace(run):
        return next((e["examples"] / e["step"] for e in reversed(run["steps"]) if e.get("examples")), None)

    ratio = pace(other) / pace(log) if pace(other) and pace(log) else 1
    return thin([(round(e["step"] * ratio, 1), e["val_error"]) for e in other["evals"] if "val_error" in e])


def same_validation(log, other):
    """False when one rival has two errors: the two runs were scored on different examples."""
    ours, theirs = rival(log), rival(other)
    return not (ours and theirs and ours[0] == theirs[0] and ours[1] != theirs[1])


def thin(points, slices=1000):
    """The lowest and the highest point of each slice, so that a spike stays visible; None where not finite."""
    size = max(1, math.ceil(len(points) / slices))
    kept = []
    for i in range(0, len(points), size):
        finite = [p for p in points[i : i + size] if math.isfinite(p[1])]
        ends = {min(finite, key=lambda p: p[1]), max(finite, key=lambda p: p[1])} if finite else {(points[i][0], None)}
        kept += sorted(ends)
    if points and kept[-1][0] != points[-1][0]:
        kept.append(points[-1] if math.isfinite(points[-1][1]) else (points[-1][0], None))
    return [(step, value if value is None else float(f"{value:.5g}")) for step, value in kept]


def data(path, against=None):
    # shortcut: reads the whole log each time, 2 s at 100,000 steps; read only the new lines when that is too slow
    page = view(read(path), read(against) if against else None)
    return json.dumps(page, allow_nan=False, separators=(",", ":"))


def saved_page(path, against=None):
    return PAGE.replace("null /* data */", data(path, against).replace("<", "\\u003c"))


def serve(path, against, show):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            kind, body = ("application/json", data(path, against)) if self.path == "/data" else ("text/html", PAGE)
            self.send_response(200)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"{url}  (Ctrl+C to stop)", flush=True)
    if show:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    parser = argparse.ArgumentParser(description="Follow a training in the browser.")
    parser.add_argument("log", type=Path)
    parser.add_argument("--against", type=Path, metavar="LOG", help="draw another run behind, at equal examples seen")
    parser.add_argument("--save", type=Path, metavar="HTML", help="write the page as one file, data inside")
    parser.add_argument("--check", action="store_true", help="print state and alarms; exit 1 when a STOP alarm stands")
    parser.add_argument("--no-open", action="store_true", help="print the address and leave the browser closed")
    args = parser.parse_args()
    for path in filter(None, (args.log, args.against)):
        if not path.is_file():
            parser.error(f"no log at {path}")
    if args.against and not same_validation(read(args.log), read(args.against)):
        parser.error(f"{args.against} was scored on other examples: the same rival has another error there")

    if args.check:
        words, stop = report(read(args.log))
        print(words)
        sys.exit(stop)
    if args.save:
        args.save.write_text(saved_page(args.log, args.against), encoding="utf-8")
        print(args.save)
    else:
        serve(args.log, args.against, show=not args.no_open)


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; connect-src 'self';
  style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<link rel="icon" href="data:,">
<title>Training</title>
<style>
:root { color-scheme: light; --ink: #141a24; --soft: #5a6576; --line: #e4e9f0; --well: #f3f6fa; --track: #c3ccd9;
  --ours: #1467d8; --none: #5a6576; --Fine: #1d7a43; --Look: #b45500; --Stop: #d23326 }
* { box-sizing: border-box; margin: 0; padding: 0 }
html, body { height: 100%; overflow: hidden; background: #fff; color: var(--ink) }
body { display: flex; flex-direction: column; max-width: 860px; margin: auto; font: 15px/20px system-ui, sans-serif;
  font-variant-numeric: tabular-nums; -webkit-text-size-adjust: 100% }
header { flex: none; display: grid; grid-template-columns: 28px minmax(0, 1fr); gap: 0 10px; align-items: center; padding: 8px 16px }
#about { grid-column: 1 / 3; height: 18px; line-height: 18px; font-size: 13px; color: var(--soft) }
h1, p, .kpis span, .one { white-space: nowrap; overflow: hidden; text-overflow: ellipsis }
h1 { height: 32px; font-size: clamp(18px, 5.4vw, 28px); line-height: 32px; letter-spacing: -.025em; font-weight: 720 }
#light { width: 28px; height: 28px; fill: none; stroke: #fff; stroke-width: 2.6; stroke-linecap: round; stroke-linejoin: round }
#advice { grid-column: 1 / 3; height: 20px; font-size: 14px; color: var(--soft) }
section { flex: 1; min-height: 0; display: flex; flex-direction: column; gap: 6px; padding: 0 16px 4px } section[hidden] { display: none }
section > p { flex: none; height: 20px; font-weight: 650 }
.kpis { flex: none; height: 48px; display: grid; grid-template-columns: minmax(0, .9fr) minmax(0, 1.12fr) minmax(0, 1.02fr); gap: 8px }
.kpis b { display: block; height: 28px; font-size: 24px; line-height: 28px; letter-spacing: -.02em; white-space: nowrap }
.kpis small { font-size: 14px; font-weight: 650; letter-spacing: 0 }
.kpis span { display: block; height: 20px; font-size: min(13px, 3.34vw); color: var(--soft) }
.kpis i { display: inline-block; width: 11px; height: 11px; border-radius: 3px; background: var(--c); margin-right: 5px; vertical-align: -1px }
.stage { position: relative; flex: 1; min-height: 120px }
.stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; cursor: ew-resize; touch-action: pan-y }
#proofs { flex: 1; min-height: 0; overflow-y: auto; list-style: none; display: grid; align-content: space-evenly }
#proofs li { display: grid; grid-template-columns: 26px minmax(0, 1fr) auto; gap: 0 10px; align-items: center; padding: 3px 0 }
#proofs svg { grid-row: 1 / 3; width: 26px; height: 26px; fill: none; stroke: #fff; stroke-width: 2.6; stroke-linecap: round; stroke-linejoin: round }
#proofs b { font-size: 17px } #proofs b.soft { font-size: 14px; font-weight: 400 } #proofs span.soft { grid-column: 2 / 4; font-size: 13px; line-height: 18px }
#proofs i { grid-column: 2 / 4; position: relative; height: 7px; margin: 3px 0 1px; border-radius: 4px; background: var(--line) }
#proofs i.off { background: none; border: 1px dashed var(--track) }
#proofs u { position: absolute; inset: 0 auto 0 0; border-radius: 4px; background: var(--c) }
#proofs s { position: absolute; top: -3px; bottom: -3px; width: 2px; background: var(--ink) }
.soft { color: var(--soft) }
#rows { flex: 0 1 auto; min-height: 96px; overflow-y: auto }
#rows button { display: grid; grid-template-columns: 96px minmax(0, 1fr) 50px 42px; gap: 0 7px; align-items: center; width: 100%; height: 24px; padding: 0 6px; border-radius: 7px; background: none; text-align: left; font-size: 14px }
#rows button[aria-pressed=true] { background: var(--well); font-weight: 650; box-shadow: inset 0 0 0 1.5px var(--track) }
#rows i { position: relative; height: 13px; border-radius: 3px; background: var(--well) }
#rows u { position: absolute; inset: 0 auto 0 0; border-radius: 3px; background: var(--c) }
#rows s { position: absolute; top: -2px; bottom: -2px; width: 2px; background: var(--ink) }
#rows b { text-align: right; color: var(--c) } #rows small { text-align: right; font-size: 13px; color: var(--soft) } #rows .cut { margin-top: 9px }
#kinds { flex: none; display: flex; gap: 6px } #kinds button { height: 32px; padding: 0 10px; border-radius: 16px; background: none; font-size: 14px; white-space: nowrap; color: var(--soft) } #kinds [aria-pressed=true] { background: var(--well); color: var(--ink); font-weight: 650 }
#cases { flex: 1 0 96px; min-height: 0; list-style: none; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px }
#cases li { min-width: 0; min-height: 0; display: flex; flex-direction: column; font-size: 13px; line-height: 17px }
#cases img { flex: 1; min-height: 0; width: 100%; object-fit: contain; object-position: left; image-rendering: pixelated }
#cases p { flex: none }
#cases.texts { display: block; overflow-y: auto } #cases.texts li { padding: 5px 0; border-top: 1px solid var(--line) }
.moment { flex: none; display: grid; grid-template-columns: 44px minmax(0, 1fr); gap: 0 8px; padding: 4px 16px 6px }
.moment p { grid-row: 1; grid-column: 1 / 3; height: 20px } #alerts { justify-self: end; font-size: 13px } #alerts::before { content: ""; display: inline-block; width: 16px; height: 6px; margin-right: 5px; border-radius: 3px; background: var(--Look); vertical-align: 2px }
.rail { position: relative } #strip { position: absolute; left: 14px; right: 14px; top: 4px; height: 6px }
#strip u { position: absolute; top: 0; bottom: 0; min-width: 4px; border-radius: 3px; background: var(--c) }
button { font: inherit; color: inherit; border: 0; cursor: pointer }
#play { width: 44px; height: 44px; border-radius: 50%; background: var(--well) } #play svg { display: block; width: 18px; margin: auto; fill: currentColor }
input { appearance: none; -webkit-appearance: none; display: block; width: 100%; height: 44px; background: none; cursor: pointer }
input::-webkit-slider-runnable-track { height: 6px; border-radius: 6px; background: linear-gradient(90deg, var(--ink) var(--at), var(--track) var(--at) var(--seen), var(--line) 0) }
input::-moz-range-track { height: 6px; border-radius: 6px; background: linear-gradient(90deg, var(--ink) var(--at), var(--track) var(--at) var(--seen), var(--line) 0) }
input::-webkit-slider-thumb { -webkit-appearance: none; width: 28px; height: 28px; margin-top: -11px; border-radius: 50%; background: #fff; border: 7px solid var(--ink) }
input::-moz-range-thumb { box-sizing: border-box; width: 28px; height: 28px; border-radius: 50%; background: #fff; border: 7px solid var(--ink) }
:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px }
nav { flex: none; display: flex; border-top: 1px solid var(--line); padding: 4px 6px }
nav button { position: relative; flex: 1; min-width: 0; height: 50px; background: none; border-radius: 12px; font-size: 13px; color: var(--soft) }
nav svg { display: block; width: 22px; height: 22px; margin: 0 auto 2px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round }
nav i { position: absolute; top: 4px; left: calc(50% + 11px); width: 10px; height: 10px; border-radius: 50%; background: var(--c); box-shadow: 0 0 0 2px #fff }
nav i[hidden] { display: none } nav [aria-selected=true] { color: var(--ours); font-weight: 650 }
@media (min-width: 700px) { nav { order: -1; border: 0; padding-top: 10px } nav button { font-size: 15px } #rows button { grid-template-columns: 160px minmax(0, 1fr) 70px 60px; height: 30px; font-size: 15px } }
</style>
<header><p id="about"></p><svg id="light" viewBox="0 0 28 28" aria-hidden="true"><circle cx="14" cy="14" r="14" stroke="none"/><path/></svg><h1 id="state" aria-live="polite"></h1><p id="advice"></p></header>
<section id="verdict" role="tabpanel" aria-labelledby="to-verdict"><p id="verdict-is"></p><div class="kpis"></div><div class="stage"><canvas role="img"></canvas></div></section>
<section id="trust" role="tabpanel" aria-labelledby="to-trust" hidden><p id="trust-is"></p><ul id="proofs"></ul></section>
<section id="missed" role="tabpanel" aria-labelledby="to-missed" hidden><p id="missed-is"></p><div id="rows"></div><div id="kinds"><button id="kind-worst"></button><button id="kind-again"></button></div><ul id="cases"></ul></section>
<section id="limit" role="tabpanel" aria-labelledby="to-limit" hidden><p id="limit-is"></p><div class="kpis"></div><div class="stage"><canvas role="img"></canvas></div></section>
<section id="engine" role="tabpanel" aria-labelledby="to-engine" hidden><p id="engine-is"></p><div class="stage"><canvas role="img"></canvas></div></section>
<div class="moment"><p id="where"></p><p id="alerts" class="soft"></p><button id="play"><svg viewBox="0 0 18 18" aria-hidden="true"><path/></svg></button><div class="rail"><div id="strip" role="img"></div><input id="moment" type="range" min="0"></div></div>
<nav role="tablist">
  <button role="tab" id="to-verdict" aria-controls="verdict"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 4v16h16M7 6c2 8 5 10 13 10"/></svg></button>
  <button role="tab" id="to-trust" aria-controls="trust"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3l8 3v6c0 5-4 8-8 9-4-1-8-4-8-9V6zM8.500 12l2.500 2.500 4.500-5"/></svg></button>
  <button role="tab" id="to-missed" aria-controls="missed"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5h16M4 12h10M4 19h5"/></svg></button>
  <button role="tab" id="to-limit" aria-controls="limit"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 21V9h7v12M11 21V4h7v17M2 21h20"/></svg></button>
  <button role="tab" id="to-engine" aria-controls="engine"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 18a9 9 0 1 1 16 0M12 14l4-6"/></svg></button>
</nav>
<script>
const saved = null /* data */;
const FR = (navigator.language || 'en').startsWith('fr'), at = id => document.getElementById(id);
const T = FR ? {
  verdict: 'Verdict', trust: 'Confiance', missed: 'Ratés', limit: 'Limite', engine: 'Moteur', units: { step: 'pas', tree: 'arbre', round: 'tour', epoch: 'époque' }, of: 'sur',
  waiting: 'En attente du premier pas', unjudged: 'Pas encore de score', eval: 'Le verdict vient avec run.eval', ahead: 'Bat le rival', reserve: 'Bat le rival, une réserve', but: 'Réserve : ', behind: 'Perd face au rival', level: 'À égalité avec le rival', alone: e => `Erreur ${e}, sans rival`,
  doubt: 'Score à ne pas croire. ', tells: name => `La réponse est dans « ${name} »`, left: t => `Encore ${t}`, lost: 'Page coupée du suivi', again: 'Relance watch.py', broke: (name, n) => `${name}, ${n}`, group: (row, e, rest) => `${row}, ${e} ratés, ${rest} ailleurs`, groupGap: (row, e, rest) => `${row} : erreur ${e}, ${rest} ailleurs`,
  errorIs: n => `Part ratée des ${n} exemples de validation`, errorOf: n => `Écart moyen sur ${n} exemples de validation`, model: 'modèle', best: n => `au mieux, ${n}`, gap: 'écart ± bruit', point: ' pt',
  trustIs: 'Peut-on croire ce score ?', size: 'Marge du hasard', sizeIs: n => `sur ${n} exemples ; un écart plus petit ne dit rien`, calm: 'Assurance annoncée', calmIs: (r, d) => `juste ${r} du temps : ${d}`, over: d => `trop sûr de ${d} pt`, under: d => `trop prudent de ${d} pt`, fair: 'bien réglé', copies: 'Copies de l’entraînement', copiesAre: 'part de la validation presque identique ; alerte à 5 %',
  units2: 'Même patient, même magasin ?', unitsAre: 'part déjà vue à l’entraînement ; alerte dès un', column: name => `Indice le plus fort : ${name}`, columnIs: 'classe bien deux exemples au hasard ; alerte à 99,5 %', good: 'Nos erreurs pour 100 du rival', goodIs: 'sous 33, trop beau pour être vrai',
  labels: 'Étiquettes douteuses', again2: n => `Douteuses : ${n}`, labelsAre: 'sûr à 90 %, d’accord avec le rival, contre l’étiquette', unmeasured: 'non mesuré',
  missedIs: 'Part ratée sur n', missedOf: 'Erreur sur n', bar: '(trait : rival)', worst: 'Pires erreurs', taken: (row, said, n) => `${row}, dit ${said} : ${n} fois`, truth: 'vrai ', said: 'dit ', sure: p => `sûr à ${p}`, none: 'Rien de mesuré', noMiss: 'Aucune erreur ici',
  trials: { data: 'Piste : plus de données', fit: 'Piste : modèle plus grand ou plus de pas' }, first: 'À lire une fois l’alerte réglée', inTraining: 'entraînement', added: 'ajouté, validation', sum: 'validation',
  engineIs: n => `Dans le moteur, ${n}`, normal: 'normal', lowest: n => `au plus bas, ${n}`, off: 'début hors cadre', alerts: 'alertes', loss: 'Perte', lr: 'Taux d’apprentissage', grad_norm: 'Norme du gradient', speed: 'Exemples par seconde', log: 'échelle log', training: 'entraînement', validation: 'validation',
  after: t => `, après ${t}`, strip: 'Moments où une alarme sonne', moment: 'Moment de l’entraînement', play: 'Rejouer', pause: 'Pause',
  signs: {
    not_finite: ['NaN ou infini', 'Vérifie les données de ce lot'], loss_grew: ['Perte qui explose', 'Divise le taux d’apprentissage par 10'], silent: ['Plus de nouvelles', 'Vérifie que le processus tourne'],
    copied: ['Copies en validation', 'Refais le partage'], shared_units: ['Mêmes unités des deux côtés', 'Refais le partage'], telling_column: ['La réponse est dans une colonne', 'Connue avant la réponse ?'], too_good: ['Trop beau pour être vrai', 'Cherche la fuite'],
    no_progress: ['Sur place', 'vérifie les étiquettes, puis le taux'], overfitting: ['Surapprentissage', 'garde le meilleur modèle'], missed_group: ['Un groupe est raté', 'ouvre ses exemples'], overconfident: ['Trop sûr de lui', 'divise les scores par un nombre'],
    rate_collapsed: ['Taux tombé trop tôt', 'vérifie la durée prévue'], gradient_jump: ['Saut du gradient', 'vérifie ce lot'], slower: ['Deux fois trop lent', 'vérifie les données et la machine'], odd_start: ['Départ anormal', 'vérifie étiquettes et échelle'],
  },
} : {
  verdict: 'Verdict', trust: 'Trust', missed: 'Missed', limit: 'Limit', engine: 'Engine', units: {}, of: 'of',
  waiting: 'Waiting for the first step', unjudged: 'No score yet', eval: 'The verdict comes with run.eval', ahead: 'Beats the rival', reserve: 'Beats the rival, one reserve', but: 'Reserve: ', behind: 'Loses to the rival', level: 'Level with the rival', alone: e => `Error ${e}, no rival`,
  doubt: 'Do not trust this score. ', tells: name => `The answer is in “${name}”`, left: t => `${t} left`, lost: 'This page lost its watcher', again: 'Start watch.py again', broke: (name, n) => `${name}, ${n}`, group: (row, e, rest) => `${row}, ${e} missed, ${rest} elsewhere`, groupGap: (row, e, rest) => `${row}: error ${e}, ${rest} elsewhere`,
  errorIs: n => `Share missed of ${n} validation cases`, errorOf: n => `Mean distance on ${n} validation cases`, model: 'model', best: n => `best, ${n}`, gap: 'gap ± noise', point: ' pt',
  trustIs: 'Can this score be believed?', size: 'Margin of chance', sizeIs: n => `on ${n} examples; a smaller gap says nothing`, calm: 'Announced confidence', calmIs: (r, d) => `right ${r} of the time: ${d}`, over: d => `${d} pt too sure`, under: d => `${d} pt too shy`, fair: 'well set', copies: 'Copies from training', copiesAre: 'share of validation nearly identical; alarm at 5%',
  units2: 'Same patient, same shop?', unitsAre: 'share already seen in training; alarm from one', column: name => `Strongest single clue: ${name}`, columnIs: 'ranks two random examples right; alarm at 99.5%', good: 'Our errors per 100 of the rival', goodIs: 'under 33, too good to be true',
  labels: 'Doubtful labels', again2: n => `Doubtful: ${n}`, labelsAre: '90% sure, agrees with the rival, against the label', unmeasured: 'not measured',
  missedIs: 'Share missed of n', missedOf: 'Error over n', bar: '(line: rival)', worst: 'Worst mistakes', taken: (row, said, n) => `${row}, said ${said}: ${n}`, truth: 'truth ', said: 'said ', sure: p => `${p} sure`, none: 'Nothing measured', noMiss: 'No mistake here',
  trials: { data: 'Try more data', fit: 'Try a larger model or more steps' }, first: 'To read once the alarm is settled', inTraining: 'training', added: 'added, validation', sum: 'validation',
  engineIs: n => `Inside the engine, ${n}`, normal: 'normal', lowest: n => `lowest, ${n}`, off: 'start out of frame', alerts: 'alarms', loss: 'Loss', lr: 'Learning rate', grad_norm: 'Gradient norm', speed: 'Examples per second', log: 'log scale', training: 'training', validation: 'validation',
  after: t => `, after ${t}`, strip: 'Moments when an alarm rings', moment: 'Moment of the training', play: 'Replay', pause: 'Pause', signs: {},
};
const LOCALE = FR ? 'fr-FR' : 'en-GB', SHAPES = { Fine: 'M8 14.500l4 4 8-9', Look: 'M14 7.500v8M14 20.500v0', Stop: 'M9 9l10 10M19 9 9 19', none: 'M9 14h10' };
document.documentElement.lang = FR ? 'fr' : 'en';

// Logged text only ever enters the page through append and textContent, which never read it as HTML.
function make(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}
const write = (id, text) => { if (at(id).textContent !== text) at(id).textContent = text; };
const whole = n => Math.round(n).toLocaleString(LOCALE);
const plain = v => v && Math.abs(v) < 1e-4 ? v.toExponential(1).replace('.0', '') : v.toLocaleString(LOCALE, { maximumSignificantDigits: 3, notation: Math.abs(v) < 1e6 ? 'standard' : 'compact' });
const SPACE = FR ? '\u202f' : '';
const percent = v => (100 * v).toLocaleString(LOCALE, { maximumFractionDigits: 1 }) + SPACE + '%';
const lasting = s => s < 60 ? `${s.toLocaleString(LOCALE, { maximumSignificantDigits: 2 })} s`
  : s < 3600 ? `${Math.floor(s / 60)} min ${String(Math.floor(s % 60)).padStart(2, '0')} s` : `${Math.floor(s / 3600)} h ${String(Math.floor(s % 3600 / 60)).padStart(2, '0')} min`;
const known = points => points.findLast(p => p[0] <= now);  // what the log said at the moment shown
const said = (point, unit) => !point ? '–' : point[1] === null ? 'NaN' : unit(point[1]);
const stretch = alarm => alarm.stands.find(([from, to]) => from <= now && (to === null || now < to));
const error = v => page.percent ? percent(v) : plain(v);
const moment = n => `${T.units[page.unit] ?? page.unit} ${whole(n)}`;
const judged = () => page.evals.findLast(e => e.step <= now);
const signed = v => (v < 0 ? '−' : v > 0 ? '+' : '') + (page.percent ? Math.abs(v).toLocaleString(LOCALE, { maximumFractionDigits: 1 }) : plain(Math.abs(v)));
const tenth = v => page.percent ? Math.round(1000 * v) / 10 : v;  // as displayed, so that sums and differences add up on screen

/* ---- the page follows one number: the step shown ---- */
let page = null, now = 0, follow = true, tab = 'verdict', row = null, playing = null, queued = false;
function go(step) {
  now = Math.max(0, Math.min(page.step, Math.round(step)));
  follow = now === page.step;
  update();
}
function take(data) {
  page = data;
  for (const alarm of page.alarms) [alarm.name, alarm.action] = T.signs[alarm.rule] ?? [alarm.name[0].toUpperCase() + alarm.name.slice(1), alarm.action];
  at('moment').max = page.end;
  write('about', page.about ? `${page.about}${FR ? ' : ' : ': '}${page.name}` : page.name);
  const place = step => `${step / page.end * 100}%`;
  at('strip').replaceChildren(...page.alarms.flatMap(alarm => alarm.stands.filter(([from]) => from > 0).map(([from, to]) =>
    make('u', { style: `--c: var(--${alarm.level}); left: ${place(from)}; width: ${place((to ?? page.step) - from)}` }))));
  at('strip').ariaLabel = T.strip; write('alerts', T.alerts); at('alerts').hidden = !at('strip').childElementCount;
  go(follow ? page.step : now);
}

function place() {  // against the rival, at the moment shown: ahead, behind, level, or null
  const e = judged(), last = known(page.curves.val_error);
  if (!page.rival || !last || last[1] === null) return null;
  const [gap, noise] = e?.gap && e.step === last[0] ? e.gap : [last[1] - page.rival[1], 0];
  return { gap, noise, word: tenth(Math.abs(gap)) <= tenth(noise) ? 'level' : gap < 0 ? 'ahead' : 'behind' };
}
function status() {
  const ringing = page.alarms.filter(stretch), blocks = ringing.find(a => a.blocks), last = known(page.curves.val_error);
  if (blocks) return [blocks.level, blocks.level === 'Stop' ? T.broke(blocks.name, moment(stretch(blocks)[0])) : blocks.rule === 'telling_column' ? T.tells(page.check.column[0]) : blocks.name, (blocks.tab === 'trust' ? T.doubt : '') + blocks.action];
  const e = judged(), against = place(), flagged = e?.rows.find(r => r[3]);
  const advice = flagged && (!ringing.length || ringing[0].rule === 'missed_group') ? T.but + (page.percent ? T.group : T.groupGap)(flagged[0], error(flagged[1]), error(flagged[4]))
    : ringing.length ? `${ringing[0].name}${FR ? ' : ' : ': '}${ringing[0].action}`
    : follow && !page.over ? page.left === null || page.left < 1 ? '' : T.left(lasting(page.left)) : e?.next ? T.trials[e.next] : '';
  if (!last || last[1] === null) return ['none', page.step ? T.unjudged : T.waiting, advice || (page.step ? T.eval : '')];
  if (!against) return [ringing.length ? 'Look' : 'none', T.alone(error(last[1])), advice];
  if (against.word === 'ahead') return ringing.length ? ['Look', T.reserve, advice] : ['Fine', T.ahead, advice];
  return [against.word === 'behind' || ringing.length ? 'Look' : 'none', T[against.word], advice];
}

function update() {
  const [level, title, advice] = page.lost ? ['Look', T.lost, T.again] : status();
  at('light').firstChild.setAttribute('fill', `var(--${level})`);
  at('light').lastChild.setAttribute('d', SHAPES[level]);
  write('state', title); at('state').style.color = level === 'none' ? '' : `var(--${level})`;
  write('advice', advice);
  document.title = `${title} (${page.name})`;
  const clock = page.clock.findLast(p => p[0] <= now), spoken = moment(now);
  write('where', spoken[0].toUpperCase() + spoken.slice(1) + (page.planned ? ` ${T.of} ${whole(page.planned)}` : '') + (clock ? T.after(lasting(clock[1])) : ''));
  const slider = at('moment'), share = step => `calc(14px + (100% - 28px) * ${step / page.end})`;
  slider.value = now;
  slider.style.setProperty('--at', share(now)); slider.style.setProperty('--seen', share(page.step));
  slider.setAttribute('aria-valuetext', at('where').textContent);
  for (const button of tabs) {
    const ringing = page.alarms.find(a => a.tab === button.getAttribute('aria-controls') && stretch(a)), badge = button.querySelector('i');
    badge.hidden = !ringing;
    if (ringing) badge.style.setProperty('--c', `var(--${ringing.level})`);
    button.title = ringing ? ringing.name : '';
  }
  ({ verdict: verdictTexts, trust: trustTexts, missed: missedTexts, limit: limitTexts, engine: () => write('engine-is', T.engineIs(moment(now))) })[tab]();
  redraw();
}
const redraw = () => { if (!queued) { queued = true; requestAnimationFrame(frame); } };
function frame(ms) {
  queued = false;
  if (playing) {
    playing.from ??= ms;
    const share = Math.min(1, (ms - playing.from) / playing.lasts), step = playing.start + (page.step - playing.start) * share;
    if (share === 1) pause();
    if (Math.round(step) !== now) go(step);
    if (playing) redraw();
  }
  ({ verdict: drawVerdict, limit: drawLimit, engine: drawEngine })[tab]?.();
}

function kpis(id, list) {
  at(id).querySelector('.kpis').replaceChildren(...list.map(([value, name, square, colour, small]) =>
    make('div', {}, make('b', colour ? { style: `color: ${colour}` } : {}, value, ...(small ? [make('small', {}, small)] : [])), make('span', {}, ...(square ? [make('i', { style: `--c: ${square}` })] : []), name))));
}
function verdictTexts() {
  const last = known(page.curves.val_error), against = place();
  write('verdict-is', page.count ? (page.percent ? T.errorIs : T.errorOf)(whole(page.count)) : FR ? 'Erreur en validation' : 'Validation error');
  const list = [[said(last, error), T.model, INK.ours]];
  if (page.rival) list.push([error(page.rival[1]), page.rival[0], INK.ink]);
  if (against) {
    const gap = page.percent ? tenth(last[1]) - tenth(page.rival[1]) : against.gap, colour = against.word === 'level' ? INK.soft : against.word === 'ahead' ? '#1d7a43' : '#b45500';
    list.push([signed(gap), T.gap, null, colour, against.noise ? ` ± ${(page.percent ? (100 * against.noise).toLocaleString(LOCALE, { maximumFractionDigits: 1 }) + T.point : plain(against.noise))}` : page.percent ? T.point : '']);
  } else { const best = record(); if (best) list.push([error(best[1]), T.best(moment(best[0])), null]); }
  kpis('verdict', list);
}
const record = () => page.curves.val_error.filter(p => p[0] <= now && p[1] !== null).reduce((a, b) => a && a[1] <= b[1] ? a : b, null);

function trustTexts() {
  const { copies, column, shared } = page.check, last = known(page.curves.val_error), e = judged(), rings = rule => page.alarms.some(a => a.rule === rule && stretch(a));
  const ratio = page.rival && page.rival[1] && last && last[1] !== null ? last[1] / page.rival[1] : null, half = page.percent && last && last[1] !== null && page.count ? 2 * Math.sqrt(last[1] * (1 - last[1]) / page.count) : null;
  const chance = e?.gap?.[1] ?? half, sure = e?.sure?.[0], right = e && page.percent ? 1 - known(page.curves.val_error)[1] : null, over = sure === undefined || right === null ? 0 : tenth(sure) - tenth(right);
  // name, value shown, sentence, filled share of the bar, place of the limit on it, alarm
  const list = [
    ...(page.percent ? [[T.size, chance === null ? null : `± ${(100 * chance).toLocaleString(LOCALE, { maximumFractionDigits: 1 })}${T.point}`, T.sizeIs(whole(page.count ?? 0))]] : []),
    [T.copies, copies ?? null, T.copiesAre, copies, .05, 'copied'],
    [T.column(column ? column[0] : '–'), column ? column[1] : null, T.columnIs, column && column[1], .995, 'telling_column'],
    [T.units2, shared ?? null, T.unitsAre, shared, 0, 'shared_units'],
    [T.good, ratio === null ? null : whole(100 * ratio), T.goodIs, ratio && Math.min(1, ratio), 1 / 3, 'too_good'],
    ...(sure !== undefined ? [[T.calm, sure, T.calmIs(percent(right), Math.abs(over) < 1 ? T.fair : (over > 0 ? T.over : T.under)(Math.abs(over).toLocaleString(LOCALE, { maximumFractionDigits: 1 })))]] : []),
    ...(page.percent ? [[T.labels, e?.doubtful ? `${whole(e.doubtful[0])} ${T.of} ${whole(page.count)}` : null, T.labelsAre]] : []),
  ];
  write('trust-is', T.trustIs);
  at('proofs').replaceChildren(...list.map(([name, value, words, fill, limit, rule]) => {
    const state = value === null ? 'none' : !rule ? 'none' : rings(rule) ? 'Look' : 'Fine';
    const line = make('li', { style: `--c: var(--${state})` }, mark(state, value === null || rule), make('span', { class: 'one' }, name), make('b', { class: value === null ? 'soft' : '' }, value === null ? T.unmeasured : typeof value === 'number' ? percent(value) : value));
    if (rule) line.append(make('i', { class: value === null ? 'off' : '' }, ...(value === null ? [] : [make('u', { style: `width: ${100 * fill}%` }), make('s', { style: `left: ${100 * limit}%` })])));
    line.append(make('span', { class: 'soft one' }, words));
    return line;
  }));
}
function mark(state, judged) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'), circle = document.createElementNS(svg.namespaceURI, 'circle'), path = document.createElementNS(svg.namespaceURI, 'path');
  svg.setAttribute('viewBox', '0 0 28 28'); svg.setAttribute('aria-hidden', 'true');
  for (const [key, value] of [['cx', 14], ['cy', 14], ['r', 13], ['fill', `var(--${judged && state === 'none' ? 'track' : state === 'none' ? 'ours' : state})`], ['stroke', 'none']]) circle.setAttribute(key, value);
  path.setAttribute('d', judged ? SHAPES[state] : 'M14 13v7M14 8v0'); svg.append(circle, path);
  return svg;
}

let order = [];
function missedTexts() {
  const e = judged(), final = page.evals.at(-1), list = at('rows'), doubtful = page.percent && page.rival;
  write('missed-is', `${page.percent ? T.missedIs : T.missedOf}${e ? `, ${moment(e.step)}` : ''}${e?.rows.some(r => r[5] !== null) ? ` ${T.bar}` : ''}`);
  // The order comes from the last evaluation, so that the rows keep their place while the moment moves.
  const classes = new Set(page.classes);
  order = final ? [...final.rows].sort((a, b) => classes.has(b[0]) - classes.has(a[0]) || b[1] - a[1]).map(r => r[0]) : [];
  if (list.childElementCount !== order.length) {
    const pick = name => () => { row = row === name ? null : name; update(); };
    list.replaceChildren(...order.map((name, i) => { const b = make('button', i && classes.has(order[i - 1]) && !classes.has(name) ? { class: 'cut' } : {}, make('span', { class: 'one' }), make('i'), make('b'), make('small')); b.addEventListener('click', pick(name)); return b; }));
  }
  const top = Math.max(1e-9, ...page.evals.filter(x => x.step >= .1 * page.end).flatMap(x => x.rows.flatMap(r => [r[1], r[5] ?? 0]))), wide = v => `${100 * Math.min(1, v / top)}%`;
  order.forEach((name, i) => {
    const [label, bar, value, count] = list.children[i].children, r = e?.rows.find(r => r[0] === name), rings = r?.[3];
    list.children[i].setAttribute('aria-pressed', row === name);
    list.children[i].style.setProperty('--c', rings ? 'var(--Look)' : '#4b8be0'); value.style.color = rings ? '' : 'var(--ink)';
    label.textContent = name; label.title = name; count.textContent = r ? whole(r[2]) : ''; value.textContent = r ? error(r[1]) : '–';
    bar.replaceChildren(...(r ? [make('u', { style: `width: ${wide(r[1])}` }), ...(r[5] !== null ? [make('s', { style: `left: min(${wide(r[5])}, 100% - 2px)` })] : [])] : []));
  });

  const chosen = (e?.worst ?? []).filter(w => row === null || (row === '' ? e.doubtful?.[1].includes(w[0]) : page.examples[w[0]]?.rows.includes(row))), cases = at('cases'), key = `${page.name} ${e?.step} ${row}`;
  const taken = e?.rows.find(r => r[0] === row)?.[6];
  write('kind-worst', taken ? T.taken(row, taken[0], whole(taken[1])) : row || T.worst); write('kind-again', T.again2(e?.doubtful ? whole(e.doubtful[0]) : '–'));
  at('kind-again').hidden = !doubtful; at('kind-again').title = T.labelsAre;
  at('kind-worst').setAttribute('aria-pressed', row !== ''); at('kind-again').setAttribute('aria-pressed', row === '');
  if (cases.dataset.key === key) return;
  cases.dataset.key = key;
  const shown = chosen.map(w => ({ ...page.examples[w[0]], id: w[0], said: w[1], sure: w[2] })).filter(x => x.look), pictures = shown.some(x => /^data:image\//.test(x.look));
  cases.className = pictures ? '' : 'texts';
  cases.replaceChildren(...(shown.length ? shown.slice(0, pictures ? 4 : 12) : []).map(x => {
    const words = [make('p', {}, T.truth, make('b', {}, x.truth)), make('p', {}, T.said, make('b', {}, x.said)), ...(x.sure === null ? [] : [make('p', { class: 'soft' }, T.sure(percent(Math.round(100 * x.sure) / 100)))])];
    if (/^data:image\//.test(x.look)) return make('li', {}, make('img', { src: x.look, alt: `${T.truth}${x.truth}` }), ...words);
    return make('li', {}, make('p', {}, x.look), make('p', { class: 'soft' }, T.truth, make('b', {}, x.truth), ', ', T.said, make('b', {}, x.said), ...(x.sure === null ? [] : [', ', T.sure(percent(Math.round(100 * x.sure) / 100))])));
  }), ...(shown.length ? [] : [make('li', { class: 'soft' }, e ? T.noMiss : T.none)]));
}

function limitTexts() {
  const train = known(page.curves.train_error), val = known(page.curves.val_error), e = judged(), rings = page.alarms.some(a => a.blocks && stretch(a));
  write('limit-is', !page.curves.train_error.length ? T.none : rings ? T.first : e?.next ? T.trials[e.next] : T.none);
  const both = train && val && train[1] !== null && val[1] !== null;
  kpis('limit', [[said(train, error), T.inTraining, INK.old], [both ? (page.percent ? signed(tenth(val[1]) - tenth(train[1])) : signed(val[1] - train[1])) : '–', T.added, INK.more, null, both && page.percent ? T.point : ''], [both ? `= ${error(val[1])}` : said(val, error), T.sum, null]]);
}

/* ---- drawings: a canvas is measured when the window changes, and only then ---- */
const LEFT = 56, RIGHT = 14, sizes = new Map(), FONT = 'system-ui, sans-serif';
const INK = { ours: '#1467d8', soft: '#5a6576', ghost: '#8c99ab', ink: '#141a24', line: '#e4e9f0', old: '#5f6f86', more: '#f0962e', Look: '#fff0dc', Stop: '#fde6e4' };
function pen(id) {
  const canvas = at(id).querySelector('canvas'), ratio = Math.min(2, devicePixelRatio || 1);
  if (!sizes.has(id)) { const box = [canvas.clientWidth, canvas.clientHeight]; sizes.set(id, box); canvas.width = Math.round(box[0] * ratio); canvas.height = Math.round(box[1] * ratio); }
  const [w, h] = sizes.get(id), c = canvas.getContext('2d');
  c.setTransform(ratio, 0, 0, ratio, 0, 0); c.clearRect(0, 0, w, h); c.lineJoin = c.lineCap = 'round';
  return { c, w, h, canvas, X: step => LEFT + (w - LEFT - RIGHT) * step / page.end };
}
function text(c, words, x, y, { size = 13, weight = 400, fill = INK.soft, align = 'left', halo = false } = {}) {
  c.font = `${weight} ${size}px ${FONT}`; c.textAlign = align;
  if (halo) { c.strokeStyle = '#fff'; c.lineWidth = 5; c.strokeText(words, x, y); }
  c.fillStyle = fill; c.fillText(words, x, y);
}
function even(low, high, count) {
  const rough = (high - low) / count, power = 10 ** Math.floor(Math.log10(rough)), step = power * [1, 2, 5, 10].find(m => m * power >= rough), ticks = [];
  for (let k = Math.ceil(low / step); k * step <= high * 1.0001; k++) ticks.push(Number((k * step).toPrecision(6)));
  return ticks;
}
// The scale covers the whole run, so that moving through it never redraws the axis.
function scale(values, top, bottom, { ratio = 8, count = 4 } = {}) {
  const above = values.filter(v => v > 0), log = Math.min(...values) >= 0 && above.length > 0 && Math.max(...above) / Math.min(...above) > ratio;
  let low = log ? Math.min(...above) / 1.4 : Math.min(0, ...values), high = Math.max(...values) * (log ? 1.15 : 1.05);
  if (high <= low) high = low + 1;
  const f = log ? v => Math.log10(Math.max(v, low)) : v => v, ticks = [];
  if (log) { const every = Math.ceil(Math.log10(high / low) / 5); for (let k = Math.floor(Math.log10(low)); 10 ** k <= high; k += every) ticks.push(10 ** k, ...(every === 1 && high / low < 3000 ? [3 * 10 ** k] : [])); }
  return { log, Y: v => bottom - (f(v) - f(low)) / (f(high) - f(low)) * (bottom - top), ticks: log ? ticks.filter(v => v >= low && v <= high) : even(low, high, count) };
}
function axis({ c, w }, { Y, ticks }, unit) {
  for (const v of ticks) { c.fillStyle = INK.line; c.fillRect(LEFT, Math.round(Y(v)), w - LEFT - RIGHT, 1); text(c, unit(v), LEFT - 7, Y(v) + 4.5, { align: 'right' }); }
}
function steps({ c, w, h, X }) {
  text(c, T.units[page.unit] ?? page.unit, LEFT - 14, h - 5, { align: 'right' });
  for (const v of even(0, page.end, w > 500 ? 6 : 3)) text(c, whole(v), X(v), h - 5, { align: X(v) > w - 40 ? 'right' : 'center' });
}
function bands({ c, X }, list, top, bottom) {
  for (const alarm of list) for (const [from, to] of alarm.stands) {
    c.fillStyle = INK[alarm.level]; c.globalAlpha = from <= now ? 1 : .45; c.fillRect(X(from), top, Math.max(3, X(to ?? page.step) - X(from)), bottom - top); c.globalAlpha = 1;
  }
}
/* A curve is full up to the last value known at the moment shown, and pale after it. */
function halves({ c, w, h, X }, points, pale, draw) {
  const reached = X(known(points)?.[0] ?? 0);
  for (const [from, to, alpha] of [[0, reached, 1], [reached, w, pale]]) { c.save(); c.beginPath(); c.rect(from, 0, to - from, h); c.clip(); c.globalAlpha = alpha; draw(); c.restore(); }
}
function curve(p, Y, points, colour, width = 2.5, pale = .25) {
  const { c, X } = p;
  halves(p, points, pale, () => {
    c.strokeStyle = colour; c.lineWidth = width; c.beginPath();
    let up = true;
    for (const [step, v] of points) { if (v === null) { up = true; continue; } up ? c.moveTo(X(step), Y(v)) : c.lineTo(X(step), Y(v)); up = false; }
    c.stroke();
  });
}
function dot({ c, X }, Y, point, colour, r = 7) {
  if (!point || point[1] === null) return;
  c.beginPath(); c.arc(X(point[0]), Y(point[1]), r, 0, 7); c.fillStyle = colour; c.fill(); c.strokeStyle = '#fff'; c.lineWidth = 2.5; c.stroke();
}
const needle = ({ c, h, X }) => { c.fillStyle = INK.ink; c.fillRect(X(now) - .75, 0, 1.5, h - 20); };
const numbers = (...lists) => lists.flat().map(p => p[1]).filter(v => v !== null);
const empty = p => { text(p.c, T.none, p.w / 2, p.h / 2, { size: 15, align: 'center' }); p.canvas.ariaLabel = T.none; };
const spoken = id => [...at(id).querySelectorAll('.kpis div')].map(d => `${d.lastChild.textContent} ${d.firstChild.textContent}`).join(', ');

function drawVerdict() {
  const p = pen('verdict'), { c, w, h, X } = p, { rival, ghost } = page, points = page.curves.val_error, all = numbers(points, ghost?.val_error ?? []);
  if (!all.length) return empty(p);
  const top = 18, bottom = h - 24, s = scale([...all, ...(rival ? [rival[1]] : [])], top, bottom), { Y } = s, noise = place()?.noise;
  bands(p, page.alarms.filter(a => a.rule === 'overfitting'), top, bottom); axis(p, s, error); steps(p);
  if (s.log) text(c, T.log, LEFT, 11);
  if (rival) {
    const line = Y(rival[1]), above = Y(rival[1] + (noise ?? 0)), under = Math.min(bottom, Y(Math.max(rival[1] - (noise ?? 0), 1e-9)));
    if (noise) { c.fillStyle = 'rgba(20,26,36,.13)'; c.fillRect(LEFT, above, w - LEFT - RIGHT, Math.max(3, under - above)); }
    c.setLineDash([6, 6]); c.strokeStyle = INK.ink; c.lineWidth = 1.8; c.beginPath(); c.moveTo(LEFT, line); c.lineTo(w - RIGHT, line); c.stroke(); c.setLineDash([]);
  }
  if (ghost) curve(p, Y, ghost.val_error, INK.ghost, 2, .35);
  curve(p, Y, points, INK.ours, 3);
  if (rival) {
    // on the side of the line that the curve leaves free at the end
    const wide = noise ?? 0, under = points.findLast(q => q[1] !== null)?.[1] > rival[1] && Y(Math.max(rival[1] - wide, 1e-9)) < bottom - 20;
    text(c, rival[0] + (wide ? ` ± ${page.percent ? (100 * wide).toLocaleString(LOCALE, { maximumFractionDigits: 1 }) + T.point : plain(wide)}` : ''), w - RIGHT - 4, under ? Y(rival[1] - wide) + 16 : Y(rival[1] + wide) - 7, { fill: INK.ink, weight: 650, align: 'right', halo: true });
  }
  needle(p);
  dot(p, Y, known(points.filter(q => q[1] !== null)), INK.ours);
  p.canvas.ariaLabel = `${at('verdict-is').textContent}: ${spoken('verdict')}`;
}
/* The error piles up: what the model already misses in training, and what validation adds. */
function drawLimit() {
  const p = pen('limit'), { c, w, h, X } = p, train = page.curves.train_error.filter(q => q[1] !== null), val = page.curves.val_error.filter(q => q[1] !== null);
  if (!train.length || !val.length) return empty(p);
  const top = 18, bottom = h - 24, all = Math.max(...numbers(train, val), 1e-9), end = Math.max(val.at(-1)[1], train.at(-1)[1]);
  const cut = end > 0 && all > 5 * end, high = (cut ? 5 * end : all) * 1.05, Y = v => bottom - Math.min(1.02, v / high) * (bottom - top), above = new Map(val), under = train.filter(q => above.has(q[0])).map(q => [q[0], Math.min(q[1], above.get(q[0]))]);
  axis(p, { Y, ticks: even(0, high, 4) }, error); steps(p);
  const area = (upper, lower, fill) => halves(p, val, .3, () => { c.beginPath(); upper.forEach(([x, v], i) => i ? c.lineTo(X(x), Y(v)) : c.moveTo(X(x), Y(v))); [...lower].reverse().forEach(([x, v]) => c.lineTo(X(x), Y(v))); c.closePath(); c.fillStyle = fill; c.fill(); });
  area(under, under.map(q => [q[0], 0]), INK.old); area(val, under, INK.more);
  curve(p, Y, val, INK.ink, 2);
  if (cut) text(c, T.off, LEFT, 12);
  needle(p); dot(p, Y, known(val), INK.ink, 6);
  p.canvas.ariaLabel = `${at('limit-is').textContent}: ${spoken('limit')}`;
}
const SEEN = { loss: ['not_finite', 'loss_grew', 'no_progress', 'overconfident', 'odd_start', 'silent'], lr: ['rate_collapsed'], grad_norm: ['gradient_jump'], speed: ['slower'] };
function drawEngine() {
  const own = Object.keys(page.curves).filter(id => !['val_error', 'train_error', 'val_loss', 'train_loss', 'loss', 'grad_norm', 'lr', 'speed'].includes(id));
  const ids = [...own, 'loss', 'lr', 'grad_norm', 'speed'].filter(id => numbers(page.curves[id], id === 'loss' ? page.curves.val_loss : []).length).slice(0, 6);
  const p = pen('engine'), { c, w, h } = p, tall = (h - 22) / ids.length;
  if (!ids.length) return empty(p);
  steps(p);
  ids.forEach((id, i) => {
    const points = page.curves[id], { val_loss, train_loss } = page.curves, from = i * tall, top = from + 28, bottom = from + tall - 8, guide = page.guides[id], list = page.alarms.filter(a => SEEN[id]?.includes(a.rule));
    const s = scale([...numbers(points, ...(id === 'loss' ? [val_loss, train_loss] : [])), ...(guide === undefined ? [] : [guide])], top, bottom, { ratio: id === 'lr' ? Infinity : 30, count: tall > 110 ? 3 : 2 });
    bands(p, list, top, bottom); axis(p, { ...s, ticks: s.ticks.length > 3 && tall < 110 ? s.ticks.filter((_, k) => k % 2 === 0) : s.ticks }, plain);
    if (guide !== undefined) { c.setLineDash([5, 5]); c.strokeStyle = INK.ink; c.lineWidth = 1.5; c.beginPath(); c.moveTo(LEFT, s.Y(guide)); c.lineTo(w - RIGHT, s.Y(guide)); c.stroke(); c.setLineDash([]); }
    const ends = id === 'loss' && val_loss.length > 0;
    curve(p, s.Y, points, ends ? '#c3ccd9' : INK.ours, ends || id === 'grad_norm' ? 1.3 : 2.5);
    if (ends) { curve(p, s.Y, train_loss, INK.soft); curve(p, s.Y, val_loss, INK.ours, 3); }
    const ringing = list.find(stretch) ?? list.find(a => a.stands.length), title = T[id] ?? id, low = ends && val_loss.filter(q => q[0] <= now && q[1] !== null).reduce((a, b) => a && a[1] <= b[1] ? a : b, null);
    text(c, title, 0, from + 16, { size: 14, weight: 650, fill: INK.ink });
    // after the title: the alarm or "normal", then the legend while it fits before the value
    const words = [...(ringing ? [[ringing.name, ringing.level === 'Stop' ? '#d23326' : '#b45500']] : list.length ? [[T.normal, '#1d7a43']] : []),
      ...(ends ? [[T.validation, INK.ours], ...(train_loss.length ? [[T.training, INK.soft]] : [])] : [])];
    let x = c.measureText(title).width + 10;
    for (const [word, colour] of words) {
      c.font = `650 13px ${FONT}`;
      const wide = c.measureText(word).width;
      if (x + wide > w - RIGHT - 62) break;
      text(c, word, x, from + 16, { weight: 650, fill: colour }); x += wide + 9;
    }
    if (low && low[0] < known(val_loss)[0] && tall > 110) {
      c.beginPath(); c.arc(p.X(low[0]), s.Y(low[1]), 5, 0, 7); c.fillStyle = '#fff'; c.fill(); c.strokeStyle = INK.ours; c.lineWidth = 2.5; c.stroke();
      text(c, T.lowest(moment(low[0])), Math.min(p.X(low[0]) - 5, w - 160), s.Y(low[1]) - 12, { fill: INK.ours, weight: 650, halo: true });
    }
    text(c, said(known((ends ? val_loss : points).filter(q => q[1] !== null || id !== 'loss')), plain), w - RIGHT, from + 17, { size: 18, weight: 700, fill: INK.ink, align: 'right' });
  });
  ids.forEach((id, i) => { c.fillStyle = INK.ink; c.fillRect(p.X(now) - .75, i * tall + 24, 1.5, tall - 30); });
  p.canvas.ariaLabel = ids.map(id => `${T[id] ?? id} ${said(known(page.curves[id]), plain)}`).join(', ');
}

/* ---- hands ---- */
const PLAY = 'M5 2.500l10 6.500-10 6.500z', PAUSE = 'M4 3h3.500v12H4zM10.500 3H14v12h-3.500z';
function icon() { at('play').querySelector('path').setAttribute('d', playing ? PAUSE : PLAY); at('play').ariaLabel = playing ? T.pause : T.play; }
function play(lasts) { const start = now === page.step ? 0 : now; playing = { start, lasts: lasts * (1 - start / page.step) }; icon(); redraw(); }
function pause() { playing = null; icon(); }
at('play').addEventListener('click', () => playing ? pause() : page.step && play(8000));
at('moment').ariaLabel = T.moment;
at('kind-worst').addEventListener('click', () => { row = null; update(); });
at('kind-again').addEventListener('click', () => { row = ''; update(); });
at('moment').addEventListener('input', event => { pause(); go(+event.target.value); });
for (const id of ['verdict', 'limit', 'engine']) {
  const canvas = at(id).querySelector('canvas');
  const move = event => { const w = sizes.get(id)[0]; pause(); go((event.clientX - canvas.getBoundingClientRect().left - LEFT) / (w - LEFT - RIGHT) * page.end); };
  canvas.addEventListener('pointerdown', event => { canvas.setPointerCapture(event.pointerId); move(event); });
  canvas.addEventListener('pointermove', event => { if (canvas.hasPointerCapture(event.pointerId)) move(event); });
}
const tabs = [...document.querySelectorAll('[role=tab]')];
function show(button) {
  tab = button.getAttribute('aria-controls');
  for (const other of tabs) { const on = other === button; other.setAttribute('aria-selected', on); other.tabIndex = on ? 0 : -1; at(other.getAttribute('aria-controls')).hidden = !on; }
  if (page) update();
}
tabs.forEach((button, i) => {
  button.append(T[button.getAttribute('aria-controls')], make('i', { hidden: '' }));
  button.addEventListener('click', () => show(button));
  button.addEventListener('keydown', event => { const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key]; if (move) { const next = tabs[(i + move + tabs.length) % tabs.length]; show(next); next.focus(); } });
});
addEventListener('resize', () => { sizes.clear(); redraw(); });

let received = '';
async function refresh() {
  const began = performance.now(), answer = await fetch('/data').then(reply => reply.text()).catch(() => null);
  if (answer === null) { received = ''; if (page) { page.lost = true; update(); } }
  else if (answer !== received) take(JSON.parse(received = answer));
  setTimeout(refresh, Math.max(2000, 10 * (performance.now() - began)));  // a long log must not slow the training
}
icon();
show(tabs[0]);
if (saved) { take(saved); if (page.step && !matchMedia('(prefers-reduced-motion: reduce)').matches) play(3000); } else refresh();
</script>
</html>
"""

if __name__ == "__main__":
    main()
