"""Follow a training in the browser. One file, standard library only, Python 3.10 or later: copy it into any project.

In the training loop:
    run = Run("runs/a.jsonl", about="Reads handwritten digits", steps=2000, classes=10,
              rival={"name": "nearest neighbour", "val_error": 0.02})
    run.step(loss=loss, grad_norm=norm, lr=rate, examples=seen)       # at every step
    run.eval(train_loss=a, val_loss=b, val_error=c, worst=[...])      # at every evaluation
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

NUMBERS = ("step", "time", "loss", "grad_norm", "lr", "examples", "train_loss", "val_loss", "val_error")


class Run:
    """Appends one JSON line per event. A file used twice keeps both runs; the page shows the last one."""

    def __init__(self, path, name=None, steps=None, classes=None, rival=None, about=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8")
        if self.file.tell():
            self.file.write("\n")  # closes a line cut by a crash
        self.n = 0
        self.clock = time.time() - time.perf_counter()  # time.time() alone moves by 16 ms jumps on Windows
        self._write("start", run=name or path.stem, about=about, steps=steps, classes=classes, rival=rival)

    def step(self, **numbers):
        self.n += 1
        self._write("step", step=self.n, **{key: as_json(value) for key, value in numbers.items()})

    def eval(self, worst=(), **numbers):
        numbers = {key: as_json(value) for key, value in numbers.items()}
        worst = [example | {"sure": as_json(example["sure"])} if "sure" in example else example for example in worst]
        self._write("eval", step=self.n, **numbers, worst=worst)

    def end(self):
        self._write("end", step=self.n)
        self.file.close()

    def _write(self, event, **fields):
        line = {"event": event, "time": round(self.clock + time.perf_counter(), 6), **fields}
        self.file.write(json.dumps(line, default=lambda scalar: scalar.item()) + "\n")
        self.file.flush()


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


def number(value):
    known = isinstance(value, (int, float)) or value in ("nan", "inf", "-inf")
    return float(value) if known else None


def finite(value):
    value = number(value)
    return value if value is not None and math.isfinite(value) else None


def read(path):
    """The last run of a log: {"start", "steps", "evals", "ended", "now"}. Lines that are not JSON are skipped."""
    log = {"start": {}, "steps": [], "evals": [], "ended": False, "now": time.time()}
    last = {"step": 0, "time": 0.0}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
            kind = event["event"]
        except (ValueError, KeyError, TypeError):
            continue
        for key in NUMBERS:
            keep = finite if key in ("step", "time") else number
            if key in event and (value := keep(event.pop(key))) is not None:
                event[key] = value
        event = last | event if kind != "start" else {"step": 0, "time": 0.0} | event
        last = {"step": event["step"], "time": event["time"]}
        if kind == "start":
            log |= {"start": event, "steps": [], "evals": [], "ended": False}
        elif kind == "step":
            log["steps"].append(event)
        elif kind == "eval":
            log["evals"].append(event)
        elif kind == "end":
            log["ended"] = True
    return log


def series(log, name):
    """The finite values of one field, as (step, value)."""
    events = log["steps"] + log["evals"]
    return [(e["step"], e[name]) for e in events if name in e and math.isfinite(e[name])]


def total(log):
    """The planned number of steps, or the steps seen so far when no plan was given."""
    return finite(log["start"].get("steps")) or (log["steps"][-1]["step"] if log["steps"] else 0)


def rival(log):
    """The rival as (name, error), or None."""
    given = log["start"].get("rival")
    if isinstance(given, dict) and (error := finite(given.get("val_error"))) is not None:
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
    classes, points = finite(log["start"].get("classes")), series(log, "loss")
    if not classes or classes < 2 or not points:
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
    evals = [e for e in log["evals"] if "train_loss" in e and "val_loss" in e]
    best, hits = 0, []
    for i, e in enumerate(evals):
        if e["val_loss"] < evals[best]["val_loss"]:
            best = i
        elif i - best >= 5 and e["train_loss"] < evals[best]["train_loss"]:
            hits.append(e["step"])
    return hits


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


# (level, rule, curve it is read on, name, when it fires, action), the most urgent first. The page holds the French.
ALARMS = [
    ("Stop", not_finite, "loss", "NaN or infinite", "A loss, gradient or error is NaN or infinite", "Check the data of that batch"),
    ("Stop", loss_grew, "loss", "exploding loss", "Loss above 3 times its start", "Divide the learning rate by 10"),
    ("Look", silent, "loss", "no news", "No line for a minute or more", "Check that the training process is alive"),
    ("Look", too_good, "val_error", "too good", "Error at a third of the rival's, or loss at half", "Look for the answer in the inputs"),
    ("Look", overfitting, "val_loss", "overfitting", "5 evaluations without a new best", "Keep the best checkpoint, add data"),
    ("Look", no_progress, "loss", "no progress", "High loss, flat for a tenth of the run", "Check the labels, then change the rate"),
    ("Look", rate_collapsed, "lr", "rate at zero too early", "Under 1% of its peak before 80% of the run", "Check the schedule's length"),
    ("Look", gradient_jump, "grad_norm", "gradient jump", "Above 10 times its median", "Check that batch, clip the gradient"),
    ("Look", slower, "speed", "half the usual speed", "Under half its median", "Check data loading and the machine"),
    ("Look", odd_start, "loss", "odd first loss", "More than 50% away from ln(classes)", "Check labels, input scale, last layer"),
]


def alarms(log):
    """Every alarm that fired, with the stretches [from, to] where it stands, the ones still standing first."""
    checks = [e["step"] for e in log["evals"]]
    found = []
    for level, rule, _, name, _, action in ALARMS:
        if hits := rule(log):
            spans = stretches(hits, checks)
            alarm = {"level": level, "rule": rule.__name__, "name": name, "action": action}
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


def state(log, found):
    """The level and the words of --check: the first standing alarm, or a verdict once the run has ended."""
    if found and found[0]["stands"]:
        level, advice = found[0]["level"], f"{found[0]['name']}. {found[0]['action']}"
        if level == "Stop" and over(log):
            return level, f"Broke at step {found[0]['stretches'][-1][0]:,.0f}: {advice}"
        return level, f"Finished, look: {advice}" if log["ended"] else f"{level}: {advice}"
    if not log["ended"]:
        return "Fine", "Fine"
    errors, bar = series(log, "val_error"), rival(log)
    if not errors:
        return "ink", "Finished"
    error, percent = errors[-1][1], bool(log["start"].get("classes"))
    if not bar:
        return "ink", f"Finished: {shown(error, percent)} error, no rival given"
    level, place = ("Fine", "ahead of") if error < bar[1] else ("Look", "behind") if error > bar[1] else ("ink", "level with")
    return level, f"Finished, {place} {bar[0]}: {shown(error, percent)} against {shown(bar[1], percent)}"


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


def report(log):
    """What --check prints, and whether a STOP alarm stands."""
    found = alarms(log)
    level, words = state(log, found)
    step, planned, elapsed, left = progress(log)
    parts = [f"step {step:,}" + (f" of {planned:,.0f}" if planned else ""), duration(elapsed)]
    if left is not None:
        parts.append(f"{duration(left)} left")
    if errors := series(log, "val_error"):
        at, error = min(errors, key=lambda point: point[1])
        parts.append(f"best error {shown(error, bool(log['start'].get('classes')))} at step {at:,.0f}")
    lines = [f"{words} ({', '.join(parts)})"]
    for i, alarm in enumerate(found):
        last = f"{alarm['stretches'][-1][0]:,.0f}"
        moment = f"since step {last}" if alarm["stands"] else f"at step {last}, passed"
        in_the_state_line = i == 0 and alarm["stands"]
        lines.append(f"  {alarm['level']}: {alarm['name']} {moment}" + ("" if in_the_state_line else f". {alarm['action']}"))
    return "\n".join(lines), level == "Stop"


def view(log, other=None):
    """All the page needs, as plain JSON: curves are (step, value), and the page shows any step of the run."""
    step, planned, _, left = progress(log)
    events = sorted(log["steps"] + log["evals"], key=lambda e: e["time"])
    origin = log["start"].get("time") or (events[0]["time"] if events else 0)
    names = ("val_error", "val_loss", "train_loss", "loss", "grad_norm", "lr")
    curves = {name: [(e["step"], e[name]) for e in events if name in e] for name in names}
    curves["speed"] = speeds(log)
    ghost = {"name": str(other["start"].get("run", "earlier run")), "val_error": beside(log, other)} if other else None
    found = {alarm["rule"]: alarm["stretches"] for alarm in alarms(log)}
    return {
        "name": str(log["start"].get("run", "training")),
        "about": str(log["start"].get("about") or ""),
        "step": step,
        "planned": planned,
        "end": max([1, step, planned or 0] + [at for at, _ in ghost["val_error"]] if ghost else [1, step, planned or 0]),
        "left": left,
        "over": over(log),
        "percent": bool(log["start"].get("classes")),
        "rival": rival(log),
        "alarms": [
            {
                "level": level,
                "rule": rule.__name__,
                "curve": curve,
                "name": name,
                "fires": fires,
                "action": action,
                "measured": bool(curves[curve]) and (rule is not odd_start or bool(finite(log["start"].get("classes")))),
                "stands": found.get(rule.__name__, []),
            }
            for level, rule, curve, name, fires, action in ALARMS
        ],
        "curves": {name: thin(points) for name, points in curves.items()},
        "clock": thin([(e["step"], e["time"] - origin) for e in events]),
        "worst": worst(log),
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


def worst(log, most=60):
    """The worst examples of each evaluation, each with the step since when it has been there without a break."""
    since, pages = {}, []
    for e in log["evals"]:
        shown_here = examples(e)
        since = {example["id"]: since.get(example["id"], e["step"]) for example in shown_here}
        if shown_here:
            pages.append({"step": e["step"], "examples": [x | {"since": since[x["id"]]} for x in shown_here]})
    every = math.ceil(len(pages) / most) or 1
    return pages[::-every][::-1]  # the last evaluation is always kept


def examples(evaluation):
    """The worst examples of an evaluation, every field but `sure` as text."""
    worst = evaluation.get("worst")
    return [
        {key: "" if example.get(key) is None else str(example[key]) for key in ("id", "image", "text", "truth", "said")}
        | {"sure": finite(example.get("sure"))}
        for example in (worst if isinstance(worst, list) else [])
        if isinstance(example, dict)
    ]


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
  --ours: #1467d8; --ghost: #8c99ab; --none: #5a6576; --Fine: #1d7a43; --Look: #b45500; --Stop: #d23326 }
* { box-sizing: border-box; margin: 0; padding: 0 }
html, body { height: 100%; overflow: hidden; background: #fff; color: var(--ink) }
body { display: flex; flex-direction: column; max-width: 860px; margin: auto; font: 15px/20px system-ui, sans-serif;
  font-variant-numeric: tabular-nums; -webkit-text-size-adjust: 100% }
header { flex: none; display: grid; grid-template-columns: 28px minmax(0, 1fr); gap: 0 10px; align-items: center; padding: 8px 16px 8px }
#about { grid-column: 1 / 3; height: 18px; line-height: 18px; font-size: 13px; color: var(--soft) }
h1, p, .kpis span, .sign span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis }
h1 { height: 32px; font-size: clamp(18px, 5.4vw, 28px); line-height: 32px; letter-spacing: -.025em; font-weight: 720 }
#light { width: 28px; height: 28px; fill: none; stroke: #fff; stroke-width: 2.6; stroke-linecap: round; stroke-linejoin: round }
#advice { grid-column: 1 / 3; height: 20px; color: var(--soft) }
section { flex: 1; min-height: 0; display: flex; flex-direction: column; gap: 6px; padding: 0 16px 4px } section[hidden] { display: none }
section > p { flex: none; height: 20px; font-weight: 650 }
.kpis { flex: none; height: 48px; display: grid; grid-template-columns: minmax(0, .88fr) minmax(0, 1.3fr) minmax(0, 1.02fr); gap: 8px }
.kpis:not(:has(:nth-child(3))) { grid-template-columns: minmax(0, .88fr) minmax(0, 2.4fr) }
.kpis b { display: block; height: 28px; font-size: 24px; line-height: 28px; letter-spacing: -.02em; white-space: nowrap }
.kpis span { display: block; height: 20px; font-size: min(13px, 3.34vw); color: var(--soft) }
.kpis i { display: inline-block; width: 14px; border-top: 3px solid var(--c); margin-right: 5px; vertical-align: 4px }
.kpis i.ring { width: 11px; height: 11px; border: 2.5px solid var(--c); border-radius: 50%; vertical-align: -1px }
.stage { position: relative; flex: 1; min-height: 120px }
.stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; cursor: ew-resize; touch-action: pan-y }
#worst { flex: 1; min-height: 0; list-style: none; display: grid; grid-auto-rows: minmax(0, 1fr); gap: 12px }
#worst.texts { display: block; overflow-y: auto } #worst.texts li { height: auto; padding: 8px 0; border-bottom: 1px solid var(--line) }
#worst.texts .text { white-space: normal; overflow-wrap: anywhere }
#worst li { min-width: 0; height: 100%; display: flex; flex-direction: column; font-size: 14px }
#worst img { flex: 1; min-height: 0; width: 100%; object-fit: contain; image-rendering: pixelated }
#worst i { flex: none; height: 5px; margin: 6px 0 4px; border-radius: 3px; background: linear-gradient(90deg, var(--Stop) var(--sure), var(--line) 0) }
#worst p { flex: none; height: 19px; line-height: 19px } #worst .soft { font-size: 13px }
.soft { color: var(--soft) }
#signs { position: relative; flex: 1; min-height: 0; display: flex; flex-direction: column }
.sign { flex: 1; min-height: 0; display: grid; grid-template: minmax(0, 1fr) 9px / 12px minmax(0, 1fr) auto; gap: 0 8px; align-items: center;
  padding: 1px 0 4px; border-radius: 6px; background: none; text-align: left }
.sign::before { content: ""; width: 12px; height: 12px; border-radius: 50%; background: var(--c) } .sign.unmeasured::before { background: none; border: 2px solid var(--track) }
.sign[aria-pressed=true] span { font-weight: 700 } .sign b { font-weight: 650; padding-right: 22px } .sign.unmeasured { color: var(--soft) }
.sign i { grid-column: 1 / 4; position: relative; height: 7px; margin: 0 14px 0 66px; border-radius: 4px; background: var(--line) } .sign i::after { content: ""; position: absolute; top: -3px; bottom: -3px; left: calc(var(--now) - .75px); width: 1.5px; background: var(--ink) }
.sign.unmeasured i { background: none; border: 1px dashed var(--track) } .sign u { position: absolute; top: 0; bottom: 0; min-width: 3px; border-radius: 4px; background: var(--c) }
.detail { flex: none; height: 48px; padding: 4px 10px; border-radius: 12px; background: var(--well) } .detail p:first-child { font-size: 13px; color: var(--soft) }
.moment { flex: none; display: grid; grid-template-columns: 44px minmax(0, 1fr); gap: 0 8px; padding: 4px 16px 6px }
.moment p { grid-column: 1 / 3; height: 20px }
button { font: inherit; color: inherit; border: 0; cursor: pointer }
#play { width: 44px; height: 44px; border-radius: 50%; background: var(--well) } #play svg { display: block; width: 18px; margin: auto; fill: currentColor }
input { appearance: none; -webkit-appearance: none; width: 100%; height: 44px; background: none; cursor: pointer }
input::-webkit-slider-runnable-track { height: 6px; border-radius: 6px; background: linear-gradient(90deg, var(--ink) var(--at), var(--track) var(--at) var(--seen), var(--line) 0) }
input::-moz-range-track { height: 6px; border-radius: 6px; background: linear-gradient(90deg, var(--ink) var(--at), var(--track) var(--at) var(--seen), var(--line) 0) }
input::-webkit-slider-thumb { -webkit-appearance: none; width: 28px; height: 28px; margin-top: -11px; border-radius: 50%; background: #fff; border: 7px solid var(--ink) }
input::-moz-range-thumb { box-sizing: border-box; width: 28px; height: 28px; border-radius: 50%; background: #fff; border: 7px solid var(--ink) }
:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px }
nav { flex: none; display: flex; border-top: 1px solid var(--line); padding: 4px 6px }
nav button { flex: 1; min-width: 0; height: 50px; background: none; border-radius: 12px; font-size: 13px; color: var(--soft) }
nav svg { display: block; width: 22px; height: 22px; margin: 0 auto 2px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round }
nav [aria-selected=true] { color: var(--ours); font-weight: 650 }
@media (min-width: 700px) { nav { order: -1; border: 0; padding-top: 10px } nav button { font-size: 15px } }
</style>
<header><p id="about"></p><svg id="light" viewBox="0 0 28 28" aria-hidden="true"><circle cx="14" cy="14" r="14" stroke="none"/><path/></svg><h1 id="state" aria-live="polite"></h1><p id="advice"></p></header>
<section id="error" role="tabpanel" aria-labelledby="to-error"><p id="error-is"></p><div class="kpis"></div><div class="stage"><canvas role="img"></canvas></div></section>
<section id="examples" role="tabpanel" aria-labelledby="to-examples" hidden><p id="when"></p><ul id="worst"></ul></section>
<section id="loss" role="tabpanel" aria-labelledby="to-loss" hidden><p id="loss-is"></p><div class="kpis"></div><div class="stage"><canvas role="img"></canvas></div></section>
<section id="engine" role="tabpanel" aria-labelledby="to-engine" hidden><p id="engine-is"></p><div class="stage"><canvas role="img"></canvas></div></section>
<section id="alarms" role="tabpanel" aria-labelledby="to-alarms" hidden><p id="alarms-are"></p><div id="signs"></div><div class="detail" aria-live="polite"><p id="fires"></p><p id="remedy"></p></div></section>
<div class="moment"><p id="where"></p><button id="play"><svg viewBox="0 0 18 18" aria-hidden="true"><path/></svg></button><input id="moment" type="range" min="0"></div>
<nav role="tablist">
  <button role="tab" id="to-error" aria-controls="error"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 4v16h16M7 6c2 8 5 10 13 10"/></svg></button>
  <button role="tab" id="to-examples" aria-controls="examples"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z"/></svg></button>
  <button role="tab" id="to-loss" aria-controls="loss"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5c3 10 8 13 16 14M4 5c3 7 9 9 16 5"/></svg></button>
  <button role="tab" id="to-engine" aria-controls="engine"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 18a9 9 0 1 1 16 0M12 14l4-6"/></svg></button>
  <button role="tab" id="to-alarms" aria-controls="alarms"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 16V11a6 6 0 0 1 12 0v5l2 2H4zM10 21h4"/></svg></button>
</nav>
<script>
const saved = null /* data */;
const FR = (navigator.language || 'en').startsWith('fr'), at = id => document.getElementById(id);
const T = FR ? {
  error: 'Erreur', examples: 'Exemples', loss: 'Perte', engine: 'Moteur', alarms: 'Alarmes',
  waiting: 'En attente du premier pas', fine: 'Rien à signaler', titled: (name, n) => `${name} au pas ${n}`, stop: 'Arrête. ',
  done: 'Fini', ended: (e, share) => share ? `Fini : ${e} d’erreur` : `Fini : erreur ${e}`, alone: 'Aucun rival donné',
  ahead: (who, e) => `Mieux que ${who} (${e})`, behind: (who, e) => `Moins bien que ${who} (${e})`, level: (who, e) => `À égalité avec ${who} (${e})`,
  next: n => `Prochaine alarme au pas ${n}`, clear: 'Aucune alarme ensuite', left: t => `Encore ${t}`, lost: 'Page coupée du suivi', again: 'Relance watch.py',
  errorIs: 'Part des exemples de validation mal classés', errorOf: 'Erreur sur les exemples de validation', lossIs: 'Perte moyenne par exemple (bas = mieux)', engineIs: n => `Valeurs au pas ${n}`, alarmsAre: 'Quand chaque alarme sonne', quiet: 'N’a pas sonné', rings: n => `Sonne au pas ${n}`,
  now: n => `au pas ${n}`, best: n => `au mieux, pas ${n}`, val: n => `validation, pas ${n}`, train: 'entraînement', batch: n => `lot ${n}`, log: 'échelle log',
  worst: n => `Les pires erreurs au pas ${n}`, before: n => `Les pires erreurs avant la casse, pas ${n}`, truth: 'vrai ', said: 'dit ', sure: p => `sûr à ${p}`, since: n => `dès le pas ${n}`,
  lr: 'Taux d’apprentissage', grad_norm: 'Norme du gradient', speed: 'Exemples par seconde',
  step: (n, of) => `Pas ${n}` + (of ? ` sur ${of}` : ''), after: t => `, après ${t}`, at: n => `pas ${n}`, times: n => `${n} fois`, unmeasured: 'non mesuré', none: 'Rien de mesuré', moment: 'Moment de l’entraînement', play: 'Rejouer', pause: 'Pause',
  signs: {
    not_finite: ['NaN ou infini', 'Perte, gradient ou erreur NaN ou infini', 'Vérifie les données de ce lot'],
    loss_grew: ['Perte qui explose', 'Perte à plus de 3 fois son départ', 'Divise le taux d’apprentissage par 10'],
    silent: ['Plus de nouvelles', 'Aucune ligne depuis au moins une minute', 'Vérifie que le processus tourne'],
    too_good: ['Trop beau', 'Erreur au tiers du rival, ou perte 2 fois plus basse', 'Cherche la réponse dans les entrées'],
    overfitting: ['Surapprentissage', '5 évaluations sans mieux, l’entraînement descend', 'Garde le meilleur modèle, ajoute des données'],
    no_progress: ['Sur place', 'Perte haute, stable sur un dixième du parcours', 'Vérifie les étiquettes, puis change le taux'],
    rate_collapsed: ['Taux tombé trop tôt', 'Taux sous 1 % de son pic avant 80 % du parcours', 'Vérifie la durée prévue pour le taux'],
    gradient_jump: ['Saut du gradient', 'Gradient à plus de 10 fois sa médiane', 'Vérifie ce lot, borne le gradient'],
    slower: ['Deux fois trop lent', 'Vitesse sous la moitié de sa médiane', 'Vérifie la lecture des données et la machine'],
    odd_start: ['Départ anormal', 'Première perte à plus de 50 % de ln(classes)', 'Vérifie étiquettes, échelle, dernière couche'],
  },
} : {
  error: 'Error', examples: 'Examples', loss: 'Loss', engine: 'Engine', alarms: 'Alarms',
  waiting: 'Waiting for the first step', fine: 'Nothing to report', titled: (name, n) => `${name} at step ${n}`, stop: 'Stop it. ',
  done: 'Finished', ended: (e, share) => share ? `Finished: ${e} error` : `Finished: error ${e}`, alone: 'No rival given',
  ahead: (who, e) => `Better than ${who} (${e})`, behind: (who, e) => `Worse than ${who} (${e})`, level: (who, e) => `Level with ${who} (${e})`,
  next: n => `Next alarm at step ${n}`, clear: 'No alarm after this', left: t => `${t} left`, lost: 'This page lost its watcher', again: 'Start watch.py again',
  errorIs: 'Share of validation examples misclassified', errorOf: 'Error on the validation examples', lossIs: 'Mean loss per example (lower is better)', engineIs: n => `Values at step ${n}`, alarmsAre: 'When each alarm rings', quiet: 'Has not rung', rings: n => `Rings at step ${n}`,
  now: n => `step ${n}`, best: n => `best, step ${n}`, val: n => `validation at ${n}`, train: 'training', batch: n => `batch ${n}`, log: 'log scale',
  worst: n => `Worst examples at step ${n}`, before: n => `Worst examples before the break, step ${n}`, truth: 'truth ', said: 'said ', sure: p => `${p} sure`, since: n => `since step ${n}`,
  lr: 'Learning rate', grad_norm: 'Gradient norm', speed: 'Examples per second',
  step: (n, of) => `Step ${n}` + (of ? ` of ${of}` : ''), after: t => `, after ${t}`, at: n => `step ${n}`, times: n => `${n} times`, unmeasured: 'not measured', none: 'Nothing measured', moment: 'Moment of the training', play: 'Replay', pause: 'Pause',
  signs: {},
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
const plain = v => v && Math.abs(v) < 1e-4 ? v.toExponential(1).replace('.0', '') : v.toLocaleString(LOCALE, { maximumSignificantDigits: 3, notation: Math.abs(v) < 1e5 ? 'standard' : 'compact' });
const percent = v => (100 * v).toLocaleString(LOCALE, { maximumFractionDigits: v < .1 ? 2 : 1 }) + (FR ? '\u202f%' : '%');
const lasting = s => s < 60 ? `${s.toLocaleString(LOCALE, { maximumSignificantDigits: 2 })} s`
  : s < 3600 ? `${Math.floor(s / 60)} min ${String(Math.floor(s % 60)).padStart(2, '0')} s` : `${Math.floor(s / 3600)} h ${String(Math.floor(s % 3600 / 60)).padStart(2, '0')} min`;
const known = points => points.findLast(p => p[0] <= now);  // what the log said at the moment shown
const said = (point, unit) => !point ? '–' : point[1] === null ? 'NaN' : unit(point[1]);
const dated = point => point ? whole(point[0]) : '–';
const stretch = alarm => alarm.stands.find(([from, to]) => from <= now && (to === null || now < to));

/* ---- the page follows one number: the step shown ---- */
let page = null, now = 0, follow = true, tab = 'error', chosen = null, playing = null, queued = false;
function go(step) {
  now = Math.max(0, Math.min(page.step, Math.round(step)));
  follow = now === page.step;
  update();
}
function take(data) {
  page = data;
  for (const alarm of page.alarms) [alarm.name, alarm.fires, alarm.action] = T.signs[alarm.rule] ?? [alarm.name[0].toUpperCase() + alarm.name.slice(1), alarm.fires, alarm.action];
  at('moment').max = page.end;
  write('about', page.about ? `${page.about}${FR ? ' : ' : ': '}${page.name}` : page.name);
  go(follow ? page.step : now);
}

function status() {
  const alarm = page.alarms.find(stretch), last = page.curves.val_error.at(-1), unit = page.percent ? percent : plain;
  if (alarm) return [alarm.level, T.titled(alarm.name, whole(stretch(alarm)[0])), (alarm.level === 'Stop' && !page.over ? T.stop : '') + alarm.action];
  if (!page.step) return ['none', T.waiting, ''];
  if (!follow) {
    const next = page.alarms.flatMap(a => a.stands.map(s => s[0])).filter(step => step > now);
    return ['Fine', T.fine, next.length ? T.next(whole(Math.min(...next))) : T.clear];
  }
  if (!page.over) return ['Fine', T.fine, page.left === null ? '' : T.left(lasting(page.left))];
  if (!last || last[1] === null) return ['none', T.done, ''];
  const title = T.ended(unit(last[1]), page.percent);
  if (!page.rival) return ['none', title, T.alone];
  const [who, bar] = page.rival, gap = last[1] - bar;
  return [gap < 0 ? 'Fine' : gap ? 'Look' : 'none', title, (gap < 0 ? T.ahead : gap ? T.behind : T.level)(who, unit(bar))];
}

function update() {
  const [level, title, advice] = page.lost ? ['Look', T.lost, T.again] : status();
  at('light').firstChild.setAttribute('fill', `var(--${level})`);
  at('light').lastChild.setAttribute('d', SHAPES[level]);
  write('state', title); at('state').style.color = level === 'none' ? '' : `var(--${level})`;
  write('advice', advice);
  document.title = `${title} (${page.name})`;
  const clock = page.clock.findLast(p => p[0] <= now);
  write('where', T.step(whole(now), page.planned && whole(page.planned)) + (clock ? T.after(lasting(clock[1])) : ''));
  const slider = at('moment'), share = step => `calc(14px + (100% - 28px) * ${step / page.end})`;
  slider.value = now;
  slider.style.setProperty('--at', share(now)); slider.style.setProperty('--seen', share(page.step));
  slider.setAttribute('aria-valuetext', at('where').textContent);
  ({ error: errorTexts, loss: lossTexts, examples: exampleTexts, engine: () => write('engine-is', T.engineIs(whole(now))), alarms: alarmTexts })[tab]();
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
  ({ error: drawError, loss: drawLoss, engine: drawEngine })[tab]?.();
}

function kpis(id, list) {
  at(id).querySelector('.kpis').replaceChildren(...list.map(([value, name, colour, ring]) =>
    make('div', {}, make('b', {}, value), make('span', {}, make('i', { style: `--c: ${colour}`, class: ring ? 'ring' : '' }), name))));
}
function errorTexts() {
  const { curves, ghost } = page, unit = page.percent ? percent : plain, best = record(), last = known(curves.val_error);
  write('error-is', page.percent ? T.errorIs : T.errorOf);
  kpis('error', [[said(last, unit), T.now(dated(last)), 'var(--ours)'], [said(best, unit), T.best(dated(best)), 'var(--ours)', true],
    ...(ghost ? [[said(known(ghost.val_error), unit), ghost.name, 'var(--ghost)']] : [])]);
}
const record = () => page.curves.val_error.filter(p => p[0] <= now && p[1] !== null).reduce((a, b) => a && a[1] <= b[1] ? a : b, null);
function lossTexts() {
  const { loss, train_loss, val_loss } = page.curves, real = points => known(points.filter(p => p[1] !== null));
  write('loss-is', T.lossIs);
  kpis('loss', [[loss, T.batch, 'var(--track)'], [val_loss, T.val, 'var(--ours)'], [train_loss, () => T.train, 'var(--soft)']]
    .filter(([points]) => points.length).map(([points, name, colour]) => [said(real(points), plain), name(dated(real(points))), colour]));
}
function exampleTexts() {
  // Once the network is broken it gives one answer to everything: its last real mistakes stay on show.
  const broken = page.alarms.find(a => a.level === 'Stop' && stretch(a)), shown = page.worst.findLast(w => w.step <= now && !(broken && w.step >= stretch(broken)[0]));
  const list = at('worst'), key = `${page.name} ${shown?.step}`;
  write('when', shown ? (broken ? T.before : T.worst)(whole(shown.step)) : T.none);
  if (list.dataset.key === key) return;
  list.dataset.key = key;
  const all = shown?.examples ?? [];
  list.className = all.some(w => w.text) ? 'texts' : '';
  list.style.gridTemplateColumns = `repeat(${all.length > 6 ? 4 : 3}, minmax(0, 1fr))`;
  list.replaceChildren(...all.map(w => make('li', {},
    ...(/^data:image\//.test(w.image) ? [make('img', { src: w.image, alt: w.id })] : [make('p', { class: 'text' }, w.text || w.id)]),
    make('p', {}, T.truth, make('b', {}, w.truth)),
    make('p', {}, T.said, make('b', {}, w.said)),
    ...(w.sure === null ? [] : [make('i', { style: `--sure: ${100 * w.sure}%` }), make('p', { class: 'soft' }, T.sure(percent(Math.round(100 * w.sure) / 100)))]),
    make('p', { class: 'soft' }, T.since(whole(w.since))))));
}
function alarmTexts() {
  const place = step => step / page.end * 100, shown = page.alarms.find(a => a.rule === chosen) ?? page.alarms.find(stretch) ?? page.alarms.find(a => a.stands.length) ?? page.alarms[0];
  if (!at('signs').childElementCount) at('signs').append(...page.alarms.map(alarm => {
    const row = make('button', { class: 'sign' }, make('span'), make('b'), make('i'));
    row.addEventListener('click', () => { chosen = alarm.rule; pause(); const first = page.alarms.find(a => a.rule === alarm.rule).stands[0]; first ? go(first[0]) : update(); });
    return row;
  }));
  page.alarms.forEach((alarm, i) => {
    const row = at('signs').children[i], [name, moment, strip] = row.children, times = alarm.stands.length;
    row.classList.toggle('unmeasured', !alarm.measured);
    row.style.setProperty('--c', `var(--${stretch(alarm) ? alarm.level : 'Fine'})`);
    row.setAttribute('aria-pressed', alarm === shown);
    name.textContent = alarm.name;
    moment.textContent = !alarm.measured ? T.unmeasured : times > 1 ? T.times(times) : times ? T.at(whole(alarm.stands[0][0])) : '';
    moment.style.color = times ? `var(--${alarm.level})` : '';
    strip.replaceChildren(...alarm.stands.map(([from, to]) => make('u', { style: `--c: var(--${alarm.level}); left: ${place(from)}%; width: ${place((to ?? page.step) - from)}%` })));
  });
  at('signs').style.setProperty('--now', `${place(now)}%`);
  write('alarms-are', T.alarmsAre); write('fires', shown.fires);
  write('remedy', stretch(shown) ? shown.action : shown.stands.length ? T.rings(whole(shown.stands[0][0])) : shown.measured ? T.quiet : T.unmeasured);
}

/* ---- drawings: a canvas is measured when the window changes, and only then ---- */
const LEFT = 66, RIGHT = 14, sizes = new Map(), FONT = 'system-ui, sans-serif';
const INK = { ours: '#1467d8', soft: '#5a6576', ghost: '#8c99ab', ink: '#141a24', line: '#e4e9f0', Look: '#fff0dc', Stop: '#fde6e4' };
function pen(id) {
  const canvas = at(id).querySelector('canvas'), ratio = Math.min(2, devicePixelRatio || 1);
  if (!sizes.has(id)) { const box = [canvas.clientWidth, canvas.clientHeight]; sizes.set(id, box); canvas.width = Math.round(box[0] * ratio); canvas.height = Math.round(box[1] * ratio); }
  const [w, h] = sizes.get(id), c = canvas.getContext('2d');
  c.setTransform(ratio, 0, 0, ratio, 0, 0); c.clearRect(0, 0, w, h); c.lineJoin = c.lineCap = 'round';
  return { c, w, h, canvas, X: step => LEFT + (w - LEFT - RIGHT) * step / page.end };
}
function write2(c, text, x, y, { size = 13, weight = 400, fill = INK.soft, align = 'left', halo = false } = {}) {
  c.font = `${weight} ${size}px ${FONT}`; c.textAlign = align;
  if (halo) { c.strokeStyle = '#fff'; c.lineWidth = 5; c.strokeText(text, x, y); }
  c.fillStyle = fill; c.fillText(text, x, y);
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
function axis({ c, w, h, X }, { Y, ticks }, unit) {
  for (const v of ticks) { c.fillStyle = INK.line; c.fillRect(LEFT, Math.round(Y(v)), w - LEFT - RIGHT, 1); write2(c, unit(v), LEFT - 8, Y(v) + 4.5, { align: 'right' }); }
}
function steps({ c, w, h, X }) {
  for (const v of even(0, page.end, w > 500 ? 6 : 3)) write2(c, whole(v), X(v), h - 5, { align: X(v) > w - 40 ? 'right' : 'center' });
}
function bands({ c, X }, curves, top, bottom) {
  for (const alarm of page.alarms) if (alarm.level === 'Stop' || curves.includes(alarm.curve)) for (const [from, to] of alarm.stands) {
    c.fillStyle = INK[alarm.level]; c.globalAlpha = from <= now ? 1 : .45; c.fillRect(X(from), top, Math.max(3, X(to ?? page.step) - X(from)), bottom - top); c.globalAlpha = 1;
  }
}
/* A curve is full up to the last value known at the moment shown, and pale after it. */
function curve({ c, w, h, X }, Y, points, colour, width = 2.5, pale = .25) {
  const reached = X(known(points)?.[0] ?? 0);
  for (const [from, to, alpha] of [[0, reached, 1], [reached, w, pale]]) {
    c.save(); c.beginPath(); c.rect(from, 0, to - from, h); c.clip(); c.globalAlpha = alpha; c.strokeStyle = colour; c.lineWidth = width; c.beginPath();
    let up = true;
    for (const [step, v] of points) { if (v === null) { up = true; continue; } up ? c.moveTo(X(step), Y(v)) : c.lineTo(X(step), Y(v)); up = false; }
    c.stroke(); c.restore();
  }
}
function dot({ c, X }, Y, point, colour, r = 7) {
  if (!point || point[1] === null) return;
  c.beginPath(); c.arc(X(point[0]), Y(point[1]), r, 0, 7); c.fillStyle = colour; c.fill(); c.strokeStyle = '#fff'; c.lineWidth = 2.5; c.stroke();
}
const needle = ({ c, h, X }) => { c.fillStyle = INK.ink; c.fillRect(X(now) - .75, 0, 1.5, h - 20); };
const numbers = (...lists) => lists.flat().map(p => p[1]).filter(v => v !== null);
const empty = p => { write2(p.c, T.none, p.w / 2, p.h / 2, { size: 15, align: 'center' }); p.canvas.ariaLabel = T.none; };

function drawError() {
  const p = pen('error'), { c, w, h, X } = p, { rival, ghost } = page, points = page.curves.val_error, unit = page.percent ? percent : plain, all = numbers(points, ghost?.val_error ?? []);
  if (!all.length) return empty(p);
  const top = 20, bottom = h - 24, s = scale([...all, ...(rival ? [rival[1]] : [])], top, bottom), { Y } = s;
  bands(p, ['val_error'], top, bottom); axis(p, s, unit); steps(p);
  if (s.log) write2(c, T.log, LEFT, 12);
  const past = points.filter(q => q[0] <= now && q[1] !== null);
  if (rival) {
    const line = Y(rival[1]);
    for (const [from, to, colour] of [[0, line, 'rgba(240,136,26,.2)'], [line, h, 'rgba(20,103,216,.2)']]) {  // behind the rival, ahead of it
      if (past.length < 2) break;
      c.save(); c.beginPath(); c.rect(0, from, w, to - from); c.clip(); c.beginPath(); c.moveTo(X(past[0][0]), line);
      for (const q of past) c.lineTo(X(q[0]), Y(q[1]));
      c.lineTo(X(past.at(-1)[0]), line); c.fillStyle = colour; c.fill(); c.restore();
    }
    c.setLineDash([6, 6]); c.strokeStyle = INK.ink; c.lineWidth = 1.8; c.beginPath(); c.moveTo(LEFT, line); c.lineTo(w - RIGHT, line); c.stroke(); c.setLineDash([]);
  }
  if (ghost) curve(p, Y, ghost.val_error, INK.ghost, 2, .35);
  curve(p, Y, points, INK.ours, 3);
  if (rival) write2(c, `${rival[0]} ${unit(rival[1])}`, LEFT + 4, Y(rival[1]) + (Y(rival[1]) > bottom - 24 ? -8 : 17), { fill: INK.ink, weight: 650, halo: true });
  needle(p);
  const best = record();
  if (best) { c.beginPath(); c.arc(X(best[0]), Y(best[1]), 6, 0, 7); c.fillStyle = '#fff'; c.fill(); c.strokeStyle = INK.ours; c.lineWidth = 2.5; c.stroke(); }
  if (best !== past.at(-1)) dot(p, Y, past.at(-1), INK.ours);
  p.canvas.ariaLabel = `${T.error}: ` + [...at('error').querySelectorAll('.kpis div')].map(d => `${d.lastChild.textContent} ${d.firstChild.textContent}`).join(', ') + (rival ? `, ${rival[0]} ${unit(rival[1])}` : '');
}
function drawLoss() {
  const p = pen('loss'), { c, w, h } = p, { loss, train_loss, val_loss } = page.curves, all = numbers(loss, train_loss, val_loss);
  if (!all.length) return empty(p);
  const top = 20, bottom = h - 24, s = scale(all, top, bottom);
  bands(p, ['loss', 'val_loss'], top, bottom); axis(p, s, plain); steps(p);
  if (s.log) write2(c, T.log, LEFT, 12);
  curve(p, s.Y, loss, '#c3ccd9', 1.2, .4); curve(p, s.Y, train_loss, INK.soft); curve(p, s.Y, val_loss, INK.ours, 3);
  needle(p); dot(p, s.Y, known(train_loss), INK.soft, 6); dot(p, s.Y, known(val_loss), INK.ours);
  p.canvas.ariaLabel = `${T.loss}: ` + [...at('loss').querySelectorAll('.kpis div')].map(d => `${d.lastChild.textContent} ${d.firstChild.textContent}`).join(', ');
}
function drawEngine() {
  const p = pen('engine'), { c, w, h } = p, list = ['lr', 'grad_norm', 'speed'].filter(id => numbers(page.curves[id]).length), tall = (h - 24) / list.length;
  if (!list.length) return empty(p);
  steps(p);
  list.forEach((id, i) => {
    const points = page.curves[id], from = i * tall, top = from + 32, bottom = from + tall - 10, s = scale(numbers(points), top, bottom, { ratio: 100, count: 2 });
    bands(p, [id], top, bottom); axis(p, s, plain); curve(p, s.Y, points, INK.ours, id === 'grad_norm' ? 1.4 : 2.5);
    write2(c, T[id], 0, from + 18, { size: 15, weight: 650, fill: INK.ink });
    write2(c, said(known(points), plain), w - RIGHT, from + 19, { size: 20, weight: 700, fill: INK.ink, align: 'right' });
  });
  list.forEach((id, i) => { c.fillStyle = INK.ink; c.fillRect(p.X(now) - .75, i * tall + 28, 1.5, tall - 34); });
  p.canvas.ariaLabel = list.map(id => `${T[id]} ${said(known(page.curves[id]), plain)}`).join(', ');
}

/* ---- hands ---- */
const PLAY = 'M5 2.500l10 6.500-10 6.500z', PAUSE = 'M4 3h3.500v12H4zM10.500 3H14v12h-3.500z';
function icon() { at('play').querySelector('path').setAttribute('d', playing ? PAUSE : PLAY); at('play').ariaLabel = playing ? T.pause : T.play; }
function play(lasts) { const start = now === page.step ? 0 : now; playing = { start, lasts: lasts * (1 - start / page.step) }; chosen = null; icon(); redraw(); }
function pause() { playing = null; icon(); }
at('play').addEventListener('click', () => playing ? pause() : page.step && play(8000));
at('moment').ariaLabel = T.moment;
at('moment').addEventListener('input', event => { pause(); chosen = null; go(+event.target.value); });
for (const id of ['error', 'loss', 'engine']) {
  const canvas = at(id).querySelector('canvas');
  const move = event => { const w = sizes.get(id)[0]; pause(); chosen = null; go((event.clientX - canvas.getBoundingClientRect().left - LEFT) / (w - LEFT - RIGHT) * page.end); };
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
  button.append(T[button.getAttribute('aria-controls')]);
  button.addEventListener('click', () => show(button));
  button.addEventListener('keydown', event => { const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key]; if (move) { const next = tabs[(i + move + tabs.length) % tabs.length]; show(next); next.focus(); } });
});
addEventListener('resize', () => { sizes.clear(); redraw(); });

let text = '';
async function refresh() {
  const began = performance.now(), answer = await fetch('/data').then(reply => reply.text()).catch(() => null);
  if (answer === null) { text = ''; if (page) { page.lost = true; update(); } }
  else if (answer !== text) take(JSON.parse(text = answer));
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
