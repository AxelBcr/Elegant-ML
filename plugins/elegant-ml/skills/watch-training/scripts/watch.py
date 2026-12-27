"""Follow a training in the browser. One file, standard library only, Python 3.10 or later: copy it into any project.

In the training loop:
    run = Run("runs/a.jsonl", steps=2000, classes=10, rival={"name": "nearest neighbour", "val_error": 0.02})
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
from bisect import insort
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import accumulate, pairwise
from pathlib import Path
from statistics import median

NUMBERS = ("step", "time", "loss", "grad_norm", "lr", "examples", "train_loss", "val_loss", "val_error")


class Run:
    """Appends one JSON line per event. A file used twice keeps both runs; the page shows the last one."""

    def __init__(self, path, name=None, steps=None, classes=None, rival=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8")
        if self.file.tell():
            self.file.write("\n")  # closes a line cut by a crash
        self.n = 0
        self.clock = time.time() - time.perf_counter()  # time.time() alone moves by 16 ms jumps on Windows
        self._write("start", run=name or path.stem, steps=steps, classes=classes, rival=rival)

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


# (level, rule, curve that carries the dot, fact, action), the most urgent first
ALARMS = [
    ("Stop", not_finite, "loss", "loss or gradient not a number", "Find the bad batch, lower the learning rate"),
    ("Stop", loss_grew, "loss", "loss above 3 times its start", "Lower the learning rate"),
    ("Look", silent, "loss", "no news", "Check that the training process is alive"),
    ("Look", too_good, "val_error", "too good", "Check for a leak"),
    ("Look", overfitting, "val_loss", "overfitting", "Keep the best checkpoint, add data or regularise"),
    ("Look", no_progress, "loss", "no progress", "Check the labels, then change the learning rate"),
    ("Look", rate_collapsed, "lr", "learning rate near zero too early", "Check the schedule"),
    ("Look", gradient_jump, "grad_norm", "gradient jump", "Check that batch, clip the gradient"),
    ("Look", slower, "speed", "half the usual speed", "Check data loading and the machine"),
    ("Look", odd_start, "loss", "first loss far from ln(classes)", "Check labels, input scale and last layer"),
]


def alarms(log):
    """Every alarm that fired, at its first step, the standing ones first. One stands until an evaluation is clean."""
    checked = log["evals"][-1]["step"] if log["evals"] else 0
    rates = series(log, "lr")
    found = []
    for level, rule, curve, fact, action in ALARMS:
        if hits := rule(log):
            if peak := max((lr for step, lr in rates if step <= hits[0]), default=0):
                action = action.replace("learning rate", f"learning rate (peak {shown(peak)})")
            alarm = {"level": level, "rule": rule.__name__, "curve": curve, "fact": fact, "action": action}
            found.append(alarm | {"step": hits[0], "stands": hits[-1] >= checked})
    return sorted(found, key=lambda alarm: not alarm["stands"])


def state(log, found):
    """The colour and the words on top of the page: the first standing alarm, or a verdict once the run has ended."""
    if found and found[0]["stands"]:
        level, advice = found[0]["level"], f"{found[0]['fact']}. {found[0]['action']}"
        if level == "Stop" and over(log):
            return level, f"Broke at step {found[0]['step']:,.0f}: {advice}"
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
    """A number as the page writes it: 3.06% or 0.0121."""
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


def view(log):
    """All the page needs, as plain JSON; times are seconds since the start."""
    events = sorted(log["steps"] + log["evals"], key=lambda e: e["time"])
    origin = log["start"].get("time") or (events[0]["time"] if events else 0)
    when = {e["step"]: e["time"] - origin for e in reversed(events)}
    elapsed = events[-1]["time"] - origin if events else 0
    step = int(events[-1]["step"]) if events else 0
    planned = finite(log["start"].get("steps"))

    found = alarms(log)
    level, words = state(log, found)
    for i, alarm in enumerate(found):
        moment = f"since step {alarm['step']:,.0f}" if alarm["stands"] else f"at step {alarm['step']:,.0f}, passed"
        in_the_state_line = i == 0 and alarm["stands"]
        alarm["said"] = f"{alarm['fact']} {moment}" + ("" if in_the_state_line else f". {alarm['action']}")
        alarm["time"] = when.get(alarm["step"], 0)
    progress = [f"step {step:,}" + (f" of {planned:,.0f}" if planned else ""), duration(elapsed)]
    if planned and step and not over(log):
        progress.append(f"{duration(elapsed / step * max(0, planned - step))} left")

    names = ("val_error", "val_loss", "train_loss", "loss", "grad_norm", "lr")
    curves = {name: [(e["time"] - origin, e[name]) for e in events if name in e] for name in names}
    curves["speed"] = [(when[step], speed) for step, speed in speeds(log)]
    # Once the network is broken it gives one answer to everything: its last real mistakes are the ones to show.
    broke = next((alarm["step"] for alarm in found if alarm["level"] == "Stop" and alarm["stands"]), math.inf)
    latest, previous = ([e for e in log["evals"] if e["step"] < broke][-1:-3:-1] + [{}, {}])[:2]
    known = {example["id"] for example in examples(previous)}
    return {
        "name": str(log["start"].get("run", "training")),
        "state": words,
        "level": level,
        "progress": ", ".join(progress),
        "over": over(log),
        "elapsed": elapsed,
        "percent": bool(log["start"].get("classes")),
        "rival": rival(log),
        "alarms": found,
        "curves": {name: thin(points) for name, points in curves.items()},
        "worst": [example | {"again": example["id"] in known} for example in examples(latest)],
        "before_break": f"{latest['step']:,.0f}" if latest and broke < math.inf else None,
    }


def examples(evaluation):
    """The worst examples of an evaluation, every field but `sure` as text."""
    worst = evaluation.get("worst")
    return [
        {key: "" if example.get(key) is None else str(example[key]) for key in ("id", "image", "text", "truth", "said")}
        | {"sure": finite(example.get("sure"))}
        for example in (worst if isinstance(worst, list) else [])
        if isinstance(example, dict)
    ]


def thin(points, slices=300):
    """The lowest and the highest point of each slice, so that a spike stays visible; None where not finite."""
    size = max(1, math.ceil(len(points) / slices))
    kept = []
    for i in range(0, len(points), size):
        finite = [p for p in points[i : i + size] if math.isfinite(p[1])]
        ends = {min(finite, key=lambda p: p[1]), max(finite, key=lambda p: p[1])} if finite else {(points[i][0], None)}
        kept += sorted(ends)
    if points and kept[-1][0] != points[-1][0]:
        kept.append(points[-1] if math.isfinite(points[-1][1]) else (points[-1][0], None))
    return kept


def data(path, against=None):
    # shortcut: reads the whole log each time, 2 s at 100,000 steps; read only the new lines when that is too slow
    page = view(read(path))
    page["ghost"] = view(read(against)) if against else None
    return json.dumps(page, allow_nan=False)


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
    parser.add_argument("--against", type=Path, metavar="LOG", help="draw another run behind, at the same elapsed time")
    parser.add_argument("--save", type=Path, metavar="HTML", help="write the page as one file, data inside")
    parser.add_argument("--check", action="store_true", help="print state and alarms; exit 1 when a STOP alarm stands")
    parser.add_argument("--no-open", action="store_true", help="print the address and leave the browser closed")
    args = parser.parse_args()
    for path in filter(None, (args.log, args.against)):
        if not path.is_file():
            parser.error(f"no log at {path}")

    if args.check:
        page = view(read(args.log))
        print(f"{page['state']} ({page['progress']})")
        for alarm in page["alarms"]:
            print(f"  {alarm['level']}: {alarm['said']}")
        sys.exit(page["level"] == "Stop")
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
:root { color-scheme: light dark; --paper: #fbfbfa; --ink: #1b1d1f; --soft: #5c6166; --line: #dcdee0;
  --val: #1f5fbf; --train: #b8500c; --ghost: #858b92; --Fine: #1d7a43; --Look: #8f5600; --Stop: #b3261e }
@media (prefers-color-scheme: dark) { :root { --paper: #15171a; --ink: #eceef0; --soft: #a3a9b0; --line: #34393f;
  --val: #7db0ff; --train: #ffab66; --ghost: #7f868e; --Fine: #7fd6a0; --Look: #ffc46b; --Stop: #ff8a80 } }
* { box-sizing: border-box }
body { margin: 0; background: var(--paper); color: var(--ink); font: 16px/1.4 system-ui, sans-serif }
main { max-width: 1180px; margin: auto; padding: 20px 16px 40px; display: grid; gap: 28px }
p, h1, h2, figure, ul { margin: 0; padding: 0 }
h1 { font-size: clamp(1.6rem, 4.5vw, 2.6rem); line-height: 1.15; text-wrap: balance }
h2 { font-size: 1rem; font-weight: 600 }
ul { list-style: none }
.soft, .keys { color: var(--soft) }
#progress { font-size: 1.15rem; margin-top: 4px }
#alarms { margin-top: 10px; display: grid; gap: 4px }
.badge { display: inline-block; min-width: 1.35em; border-radius: 1em; text-align: center; font-weight: 700;
  font-size: .8em; line-height: 1.35em; color: var(--paper) }
.pair, .trio { display: grid; gap: 28px }
.keys { display: flex; flex-wrap: wrap; gap: 0 20px; align-items: baseline; align-content: start }
.keys b { color: var(--ink); font-size: 1.5rem; font-variant-numeric: tabular-nums }
#error span:first-child b { font-size: 2.2rem }
.keys i { display: inline-block; width: 20px; border-top: 3px solid; vertical-align: middle; margin-right: 6px }
svg { display: block; width: 100%; height: 260px }
.trio svg { height: 130px }
svg text { fill: var(--soft); font-size: 12px }
svg .number { fill: var(--paper); font-weight: 700; font-size: 11px }
#worst ul { display: grid; gap: 12px; margin-top: 8px; grid-template-columns: repeat(auto-fill, minmax(min(150px, 30%), 1fr)) }
#worst ul.texts { grid-template-columns: repeat(auto-fill, minmax(min(260px, 100%), 1fr)) }
#worst li { border: 1px solid var(--line); border-radius: 8px; padding: 10px; overflow-wrap: anywhere }
#worst li.again { border: 2px solid var(--soft); padding: 9px }
#worst i { display: inline-block; width: 14px; height: 14px; border: 2px solid var(--soft); border-radius: 3px; vertical-align: -2px }
#worst img { display: block; width: 96px; max-width: 100%; aspect-ratio: 1; object-fit: contain; image-rendering: pixelated }
#worst li > :first-child { margin-bottom: 6px }
.spoken { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%) }
@media (min-width: 860px) {
  .pair { grid-template-columns: 1fr 1fr; row-gap: 0 }
  .pair figure { display: grid; grid-row: span 3; grid-template-rows: subgrid }
  .trio { grid-template-columns: 1fr 1fr 1fr }
}
[hidden] { display: none !important }
</style>
<main>
  <header>
    <p id="name" class="soft"></p>
    <h1 id="state" aria-live="polite">Waiting for the log</h1>
    <p id="progress"></p>
    <ul id="alarms"></ul>
  </header>
  <div class="pair">
    <figure id="error"><h2>Validation error</h2><p class="keys"></p><svg role="img"></svg></figure>
    <figure id="loss"><h2>Loss</h2><p class="keys"></p><svg role="img"></svg></figure>
  </div>
  <section id="worst"><h2></h2><p class="soft"><i></i> also here at the previous evaluation</p><ul></ul></section>
  <div class="trio">
    <figure id="grad_norm"><h2>Gradient norm</h2><p class="keys"></p><svg role="img"></svg></figure>
    <figure id="lr"><h2>Learning rate</h2><p class="keys"></p><svg role="img"></svg></figure>
    <figure id="speed"><h2>Examples per second</h2><p class="keys"></p><svg role="img"></svg></figure>
  </div>
</main>
<script>
const saved = null /* data */;
const at = id => document.getElementById(id);
const space = document.querySelector('svg').namespaceURI;

// Logged text only ever enters the page through append and setAttribute, which never read it as HTML.
function make(tag, attributes = {}, ...children) {
  const drawn = ['path', 'line', 'circle', 'text', 'clipPath', 'rect'].includes(tag);
  const node = drawn ? document.createElementNS(space, tag) : document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

const plain = v => Math.abs(v) >= 1e6 || (v && Math.abs(v) < 1e-4) ? v.toExponential(1).replace('.0', '')
  : v.toLocaleString('en', {maximumSignificantDigits: 3});
const percent = v => Number((100 * v).toFixed(v < 0.1 ? 2 : 1)) + '%';

function evenTicks(low, high, count) {
  const rough = (high - low) / count, power = 10 ** Math.floor(Math.log10(rough));
  const step = power * [1, 2, 5, 10].find(m => m * power >= rough);
  const ticks = [];
  for (let k = Math.ceil(low / step); k * step <= high * 1.0001; k++) ticks.push(Number((k * step).toPrecision(6)));
  return ticks;
}
function decades(low, high) {
  const first = Math.floor(Math.log10(low)), last = Math.floor(Math.log10(high)), every = Math.ceil((last - first) / 5);
  const ticks = [];
  for (let k = first; k <= last; k += every) ticks.push(10 ** k, ...(last - first < 4 ? [3 * 10 ** k] : []));
  return ticks.filter(v => v >= low && v <= high);
}
function timeTicks(end, count) {
  const step = [.1, .2, .5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200, 18000, 36000, 86400, 172800, 604800]
    .find(s => end / s <= count) || end;
  const [unit, name] = step < 60 ? [1, 's'] : step < 3600 ? [60, 'min'] : [3600, 'h'];
  const ticks = [];
  for (let k = 0; k * step <= end; k++) ticks.push([k * step, Number((k * step / unit).toFixed(1)) + ' ' + name]);
  return ticks;
}

/* series: [{key, name, points, colour, dash, faint, value}], the first on top. A faint one has no entry in the legend. */
function chart(id, page, series, {unit = plain, top = Infinity, log = false} = {}) {
  const figure = at(id), svg = figure.querySelector('svg'), heading = figure.querySelector('h2');
  const title = heading.dataset.title ??= heading.textContent;
  const values = series.flatMap(s => s.points.map(p => p[1])).filter(v => v !== null);
  figure.hidden = !values.length;
  if (figure.hidden) return;

  const said = v => v === undefined ? 'none yet' : v === null ? 'not a number' : unit(v);
  const named = series.filter(s => !s.faint);
  figure.querySelector('.keys').replaceChildren(...named.map(s => make('span', {},
    ...(named.length > 1 ? [make('i', {style: `border-color: var(--${s.colour}); border-top-style: ${s.dash ? 'dashed' : 'solid'}`})] : []),
    s.name ? s.name + ' ' : '', make('b', {}, said(s.value)))));
  svg.setAttribute('aria-label', `${title}: ` + named.map(s => `${s.name} ${said(s.value)}`.trim()).join(', '));

  let low = Math.min(...values), high = Math.min(top, Math.max(...values));
  log = log && low > 0 && high / low > 30;
  heading.textContent = title + (log ? ', log scale' : '');
  if (!log) { low = Math.min(0, low); high = high > low ? low + (high - low) * 1.05 : low + 1; }
  const cut = series.filter(s => s.points.some(p => p[1] > high));
  const width = svg.clientWidth, height = svg.clientHeight, left = 52, right = 12, above = cut.length ? 28 : 12, below = 24;
  const end = Math.max(...series.flatMap(s => s.points.map(p => p[0]))) || 1;
  const f = log ? Math.log10 : v => v;
  const x = t => left + (width - left - right) * t / end;
  const y = v => above + (height - above - below) * (1 - (f(v) - f(low)) / (f(high) - f(low)));
  svg.replaceChildren(make('clipPath', {id: `${id}-plot`}, make('rect', {x: 0, y: above - 3, width, height})));

  let ticks = log ? decades(low, high) : evenTicks(low, high, height > 200 ? 5 : 3);
  for (const v of ticks) svg.append(
    make('line', {x1: left, x2: width - right, y1: y(v), y2: y(v), stroke: 'var(--line)', 'stroke-width': v === 0 ? 2 : 1}),
    make('text', {x: left - 8, y: y(v) + 4, 'text-anchor': 'end'}, unit(v)));
  for (const [t, label] of timeTicks(end, width > 400 ? 6 : 4))
    svg.append(make('text', {x: x(t), y: height - 5, 'text-anchor': !t ? 'start' : x(t) > width - 40 ? 'end' : 'middle'}, label));

  for (const s of [...series].reverse()) {
    let path = '', pen = 'M';
    for (const [t, v] of s.points) {
      if (v === null) { pen = 'M'; continue; }
      path += `${pen}${x(t).toFixed(1)} ${y(v).toFixed(1)}`;
      pen = 'L';
    }
    svg.append(make('path', {d: path, 'clip-path': `url(#${id}-plot)`, fill: 'none', stroke: `var(--${s.colour})`, 'stroke-width': s.faint ? 1 : 2.5,
      opacity: s.faint ? .45 : 1, 'stroke-dasharray': s.dash ? '7 5' : 'none', 'stroke-linejoin': 'round', 'stroke-linecap': 'round'}));
  }
  const marks = cut.map(s => {
    const [t0, v0] = s.points.findLast(p => p[1] > high), [t1, v1] = s.points.find(p => p[0] > t0 && p[1] !== null) || [t0, 0];
    const mark = x(t0 + (t1 - t0) * (v0 - high) / (v0 - v1));
    svg.append(make('path', {d: `M${mark - 6} ${above - 5}l6 -10l6 10z`, fill: `var(--${s.colour})`}));
    return mark;
  });
  if (cut.includes(series[0])) svg.append(make('text', {x: Math.min(Math.max(...marks) + 12, width - 100), y: above - 5,
    style: `fill: var(--${series[0].colour})`}, `up to ${unit(Math.max(...series[0].points.map(p => p[1])))}`));
  page.alarms.forEach((alarm, i) => {
    const curve = series.find(s => s.key === alarm.curve);
    if (!curve) return;
    const finite = curve.points.filter(p => p[1] !== null);
    const [t, v] = finite.filter(p => p[0] <= alarm.time + 1e-6).pop() || finite[0] || [0, low];
    svg.append(make('circle', {cx: x(t), cy: Math.max(9, y(v)), r: 8, fill: `var(--${alarm.level})`, stroke: 'var(--paper)', 'stroke-width': 2}),
      make('text', {x: x(t), y: Math.max(9, y(v)) + 4, 'text-anchor': 'middle', class: 'number'}, i + 1));
  });
}

const badge = (alarm, i) => make('span', {class: 'badge', style: `background: var(--${alarm.level})`}, i + 1);
const last = points => points.at(-1)?.[1];
const laterHalf = points => points.slice(points.length >> 1).map(p => p[1]);

function show(page) {
  const {curves, ghost, rival} = page;
  document.title = `${page.state} (${page.name})`;
  at('name').textContent = page.name + (ghost ? `, against ${ghost.name}` : '');
  if (at('state').dataset.said !== page.state) {
    at('state').dataset.said = page.state;
    at('state').style.color = `var(--${page.level})`;
    at('state').replaceChildren(page.state);
  }
  at('progress').textContent = page.progress;
  at('alarms').replaceChildren(...page.alarms.map((a, i) => make('li', {}, badge(a, i), ' ' + a.said)));

  const unit = page.percent ? percent : plain;
  const error = [{key: 'val_error', name: 'this run', points: curves.val_error, colour: 'val', value: last(curves.val_error)}];
  const end = Math.max(page.elapsed, ghost ? ghost.elapsed : 0);
  if (rival) error.push({name: rival[0], points: [[0, rival[1]], [end, rival[1]]], colour: 'ink', dash: true, value: rival[1]});
  if (ghost) error.push({name: 'earlier run', points: ghost.curves.val_error, colour: 'ghost',
    value: last(ghost.curves.val_error.filter(p => p[0] <= page.elapsed))});
  // The early errors are cut at the top, with a mark, so that the gap to the rival stays readable above a visible zero.
  const top = Math.max(rival ? 4 * rival[1] : 0, ...[page, ghost].flatMap(run => run ? laterHalf(run.curves.val_error) : []).map(v => 1.2 * v));
  chart('error', page, error, {unit, top: top || Infinity});

  const strong = curves.train_loss.length > 0;
  chart('loss', page, [
    ...(strong ? [{name: 'train', points: curves.train_loss, colour: 'train', value: last(curves.train_loss)}] : []),
    ...(curves.val_loss.length ? [{key: 'val_loss', name: 'validation', points: curves.val_loss, colour: 'val', value: last(curves.val_loss)}] : []),
    {key: 'loss', name: 'train', points: curves.loss, colour: 'train', faint: strong, value: last(curves.loss)},
  ], {log: true});
  for (const id of ['grad_norm', 'lr', 'speed']) {
    const peak = id === 'lr' && page.over && curves.lr.length;
    chart(id, page, [{key: id, name: peak ? 'peak' : '', points: curves[id], colour: 'ink',
      value: peak ? Math.max(...curves.lr.map(p => p[1])) : last(curves[id])}], {log: id === 'grad_norm'});
  }

  at('worst').hidden = !page.worst.length;
  at('worst').querySelector('h2').textContent = 'Worst examples' + (page.before_break ? ` before the break, step ${page.before_break}` : '');
  at('worst').querySelector('p').hidden = !page.worst.some(w => w.again);
  at('worst').querySelector('ul').className = page.worst.some(w => w.text) ? 'texts' : '';
  at('worst').querySelector('ul').replaceChildren(...page.worst.map(w => make('li', {class: w.again ? 'again' : ''},
    ...(/^data:image\//.test(w.image) ? [make('img', {src: w.image, alt: `example ${w.id}`})] : w.text ? [make('p', {}, w.text)] : []),
    make('p', {}, 'truth ', make('b', {}, w.truth)),
    make('p', {}, 'said ', make('b', {}, w.said)),
    ...(w.sure !== null ? [make('p', {class: 'soft'}, `${Math.round(100 * w.sure)}% sure`)] : []),
    ...(w.again ? [make('span', {class: 'spoken'}, 'also here at the previous evaluation')] : []))));
}

let page = saved, text = '';
addEventListener('resize', () => page && show(page));
async function refresh() {
  const began = performance.now();
  const answer = await fetch('/data').then(reply => reply.text()).catch(() => null);
  if (answer === null) {
    text = '';
    if (page) show(page = {...page, level: 'Look', state: 'Look: this page lost its watcher. Start watch.py again'});
  } else if (answer !== text) show(page = JSON.parse(text = answer));
  setTimeout(refresh, Math.max(2000, 10 * (performance.now() - began)));  // a long log must not slow the training
}
saved ? show(saved) : refresh();
</script>
</html>
"""

if __name__ == "__main__":
    main()
