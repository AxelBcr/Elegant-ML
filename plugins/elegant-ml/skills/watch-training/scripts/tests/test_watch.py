import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "watch.py"
sys.path.insert(0, str(SCRIPT.parent))

import watch  # noqa: E402

STEADY = {"rows": [["a", 0.03, 100, 0.0, 0.03], ["b", 0.03, 100, 0.0, 0.03]], "worse": [0.0, 0.01]}


def a_log(steps=100, evals=20, ended=True, start=None, check=None, judged=None, **curves):
    """A healthy log of 100 steps, one per second; each curve given is a function of the step, `judged` too."""
    healthy = {
        "loss": lambda n: 2.3 * math.exp(-n / 25),
        "grad_norm": lambda n: 1.0,
        "lr": lambda n: 0.1,
        "train_loss": lambda n: 2.3 * math.exp(-n / 25),
        "val_loss": lambda n: 2.5 * math.exp(-n / 30),
        "val_error": lambda n: 0.9 * math.exp(-n / 30),
        "train_error": lambda n: 0.7 * math.exp(-n / 30),
        "time": lambda n: float(n),
    }
    value = healthy | curves
    log = watch.nothing({"steps": 100, "classes": ["a", "b"] * 5, "rival": {"name": "r", "error": 0.05}, "time": 0.0} | (start or {}))
    log["check"] = {"copies": 0.0, "column": ["x", 0.6], "shared": None} | (check or {})
    log["steps"] = [
        {"step": n, "examples": 32 * n} | {k: value[k](n) for k in ("time", "loss", "grad_norm", "lr")}
        for n in range(1, steps + 1)
    ]
    log["evals"] = [
        {"step": n}
        | {k: value[k](n) for k in ("time", "train_loss", "val_loss", "val_error", "train_error")}
        | {"gap": [value["val_error"](n) - 0.05, 0.01]}
        | STEADY
        | (judged(n) if judged else {})
        for n in range(100 // evals, steps + 1, 100 // evals)
    ]
    return log | {"ended": ended, "now": value["time"](steps) + 1}


SICK = {
    "not_finite": {"loss": lambda n: math.nan if n >= 50 else 1.0},
    "loss_grew": {"loss": lambda n: 2.3 if n < 50 else 9.0},
    "odd_start": {"loss": lambda n: 12 * math.exp(-n / 5)},
    "gradient_jump": {"grad_norm": lambda n: 50.0 if n == 60 else 1.0},
    "no_progress": {"loss": lambda n: 2.3},
    "rate_collapsed": {"lr": lambda n: 0.1 if n < 40 else 1e-5},
    "slower": {"time": lambda n: n if n < 50 else 50 + 4.0 * (n - 50)},
    "too_good": {"val_error": lambda n: 0.001},
    "overconfident": {"val_loss": lambda n: 1 + abs(n - 30) / 50},
    "overfitting": {"judged": lambda n: {"worse": [0.04 if n > 60 else 0.0, 0.01]}},
    "missed_group": {"judged": lambda n: {"rows": [["a", 0.5, 100, 0.35, 0.03]]}},
    "copied": {"check": {"copies": 0.2}},
    "shared_units": {"check": {"shared": 0.01}},
    "telling_column": {"check": {"column": ["tax", 0.999]}},
}


def rules(log):
    return [alarm["rule"] for alarm in watch.alarms(log)]


def test_a_healthy_run_raises_no_alarm():
    assert rules(a_log()) == []


@pytest.mark.parametrize("rule", SICK)
def test_each_alarm_fires_on_its_fault(rule):
    assert rule in rules(a_log(**SICK[rule]))


@pytest.mark.parametrize(
    "twin",
    [
        {"lr": lambda n: 0.01 * n if n < 10 else 0.05 * (1 + math.cos(math.pi * n / 100))},
        {"grad_norm": lambda n: 1 + n % 3},
        {"loss": lambda n: max(0.1, 2.3 - n / 20)},
        {"judged": lambda n: {"worse": [0.04 if n == 60 else 0.0, 0.01]}},  # worse once, by chance
        {"judged": lambda n: {"rows": [["a", 0.5, 100, 0.35 if n == 60 else 0.0, 0.03]]}},
        {"judged": lambda n: {"rows": [["a", 0.5, 10, 0.35, 0.03]]}},  # ten examples prove nothing
        {"judged": lambda n: {"rows": [["a", 0.9, 100, 0.8, 0.3]] if n < 20 else [["a", 0.03, 100, 0, 0.03]]}},
    ],
)
def test_healthy_twins_stay_quiet(twin):
    assert rules(a_log(**twin)) == []


def test_silence_is_an_alarm_until_the_run_ends():
    assert rules(a_log(steps=60, ended=False)) == []
    dead = a_log(steps=60, ended=False) | {"now": 500.0}
    assert rules(dead) == ["silent"]
    assert rules(dead | {"ended": True}) == []


def test_an_alarm_passes_once_an_evaluation_is_clean():
    log = a_log(ended=False, **SICK["gradient_jump"])
    words, stop = watch.report(log)
    state, jump, *_ = words.splitlines()
    assert state.startswith("Fine (") and not stop
    assert jump == "  Look: gradient jump, at step 60, passed. Check that batch, clip the gradient"


def test_an_alarm_that_comes_back_is_dated_by_its_return():
    log = a_log(loss=lambda n: math.nan if n == 20 or n >= 70 else 1.0)
    [alarm] = [alarm for alarm in watch.alarms(log) if alarm["rule"] == "not_finite"]
    assert alarm["stretches"] == [[20, 25], [70, None]]
    assert watch.report(log)[0].startswith("Broke at step 70:")


@pytest.mark.parametrize(
    "given, words",
    [
        ({}, "Finished, ahead of r: 3.21% against 5%"),
        ({"judged": lambda n: {"gap": [-0.018, 0.02]}}, "Finished, too close to r: 3.21% against 5%"),
        ({"start": {"rival": {"name": "r", "error": 0.0111}}, "judged": lambda n: {"gap": [0.021, 0.01]}}, "Finished, behind r: 3.21% against 1.11%"),
        ({"start": {"rival": None}}, "Finished: 3.21% error, no rival given"),
        (SICK["overfitting"], "Finished, ahead of r: 3.21% against 5%. One reserve: overfitting. Keep the best checkpoint, add data"),
        (SICK["telling_column"], "Do not trust this score: a column gives the answer. Ask when that column is filled in"),
        (SICK["not_finite"] | SICK["copied"], "Broke at step 50: NaN or infinite. Check the data of that batch"),
    ],
)
def test_a_finished_run_gets_a_verdict(given, words):
    log = a_log(**given)
    assert watch.state(log, watch.alarms(log))[1] == words


def test_a_broken_run_whose_process_died_is_over():
    log = a_log(ended=False, **SICK["not_finite"])
    assert watch.report(log)[0].startswith("Stop: NaN or infinite.")
    assert watch.report(log | {"now": 500.0})[0].startswith("Broke at step 50:")


def test_the_next_trial_follows_the_place_of_the_error():
    assert watch.next_trial({"train_error": 0.02, "val_error": 0.10}) == "data"
    assert watch.next_trial({"train_error": 0.08, "val_error": 0.10}) == "fit"
    assert watch.next_trial({"val_error": 0.10}) is None and watch.next_trial({"train_error": math.nan, "val_error": 0.1}) is None
    assert "To try first" not in watch.report(a_log(**SICK["copied"]))[0]  # a score in doubt leads nowhere


def test_another_run_is_placed_at_equal_examples_seen():
    twice_the_batch = a_log()
    for step in twice_the_batch["steps"]:
        step["examples"] *= 2
    assert [at for at, _ in watch.beside(a_log(), twice_the_batch)][:2] == [10, 20]


def test_runs_scored_on_different_examples_are_refused(tmp_path):
    for name, error in (("a", 0.01), ("b", 0.02)):
        watch.Run(tmp_path / f"{name}.jsonl", rival=("r", error)).end()
    command = [sys.executable, str(SCRIPT), str(tmp_path / "a.jsonl"), "--save", str(tmp_path / "a.html")]
    refused = subprocess.run([*command, "--against", str(tmp_path / "b.jsonl")], capture_output=True, text=True)
    assert refused.returncode == 2 and "scored on other examples" in refused.stderr and not (tmp_path / "a.html").exists()


def test_numbers_read_as_on_the_page():
    assert [watch.shown(v, percent=True) for v in (0, 0.0306, 0.05, 0.3125, 1)] == ["0%", "3.06%", "5%", "31.3%", "100%"]
    assert [watch.shown(v) for v in (0.012088, 2.0, 12345)] == ["0.0121", "2", "12,300"]


def test_an_evaluation_counts_misses_by_class_and_group(tmp_path):
    truth, rival = np.array([0, 0, 1, 1]), np.array([1, 0, 1, 1])
    scores = np.array([[0.05, 0.95], [0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    run = watch.Run(tmp_path / "a.jsonl", truth, classes=["cat", "dog"], rival=("r", rival), groups=np.array(["x", "y", "x", "y"]))
    run.step(loss=0.7)
    run.eval(scores, train=(scores, truth))
    run.end()
    log = watch.read(tmp_path / "a.jsonl")
    [e] = log["evals"]
    assert (e["val_error"], e["train_error"], e["gap"][0]) == (0.5, 0.5, 0.25)
    assert [[name, error, count] for name, error, count, *_ in e["rows"]] == [["cat", 0.5, 2], ["dog", 0.5, 2], ["x", 0.5, 2], ["y", 0.5, 2]]
    assert e["doubtful"] == [1, [0]]  # sure, wrong, and the rival says the same
    assert [row[5:] for row in e["rows"]] == [[0.5, ["dog", 1]], [0.0, ["cat", 1]], [0.5, None], [0.0, None]]
    assert e["sure"] == [pytest.approx(0.8125)]
    assert [(i, said) for i, said, _ in e["worst"]] == [(0, "dog"), (3, "cat")]
    assert log["examples"][0]["truth"] == "cat" and log["examples"][0]["rival"] == "dog" and log["examples"][0]["rows"] == ["cat", "x"]


def test_a_measure_is_judged_by_its_distance(tmp_path):
    truth = np.array([10.0, 20.0, 30.0])
    run = watch.Run(tmp_path / "a.jsonl", truth, rival=("yesterday", truth + 4))
    run.step(loss=1.0)
    run.eval(truth + 1)
    run.eval(np.array([np.nan, 1, 1]))
    good, broken = watch.read(tmp_path / "a.jsonl")["evals"]
    assert (good["val_error"], good["gap"]) == (1.0, [-3.0, 0.0]) and math.isnan(broken["val_error"]) and "rows" not in broken


def test_copies_are_found_and_neighbours_are_left_alone():
    rng = np.random.default_rng(0)
    for spread in (np.ones(5), np.array([1, 1000, 0.1, 5, 1])):  # one unit for all columns, then mixed units
        x, x_val = rng.normal(size=(400, 5)) * spread, rng.normal(size=(100, 5)) * spread
        assert watch.copies(x, x_val) < 0.05
        x_val[:30] = x[:30] + 0.01 * spread * rng.normal(size=(30, 5))
        assert 0.28 <= watch.copies(x, x_val) <= 0.4
    assert watch.copies(np.ones((50, 3)), np.ones((10, 3))) is None


def test_the_telling_column_is_named():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    x = np.column_stack([rng.normal(size=600), np.ones(600), y == 2])
    name, score = watch.column(x, y, ["a", "b", "c"], ["age", "one", "stamp"])
    assert name == "stamp" and score == 1.0
    target = rng.normal(size=600)
    assert watch.column(np.column_stack([rng.normal(size=600), np.ones(600), np.exp(target)]), target, None)[0] == "3"
    assert watch.column(rng.normal(size=(600, 2)), target, None)[1] < 0.6


def test_shared_units_are_counted(tmp_path):
    run = watch.Run(tmp_path / "a.jsonl", np.zeros(4), classes=["a", "b"])
    x = np.random.default_rng(0).normal(size=(40, 2))
    run.check(x, np.arange(40) % 2, x[:4] + 9, units=(["ann", "bob"], ["bob", "cid", "dan", "eve"]))
    assert watch.read(tmp_path / "a.jsonl")["check"]["shared"] == 0.25


def test_log_round_trip_with_nan_and_a_cut_last_line(tmp_path):
    path = tmp_path / "runs" / "a.jsonl"
    run = watch.Run(path, steps=3, classes=["a", "b"])
    run.step(loss=np.float32(2.5), examples=np.int64(32))
    run.step(loss=float("nan"), grad_norm=float("inf"), examples=64)
    run.eval(val_loss=-math.inf)
    with path.open("a") as file:
        file.write('{"event":"step","step":3,"lo')
    strict = [json.loads(line, parse_constant=pytest.fail) for line in path.read_text().splitlines()[:-1]]
    assert strict[2]["loss"] == "nan" and strict[2]["grad_norm"] == "inf" and strict[3]["val_loss"] == "-inf"

    log = watch.read(path)
    assert len(log["steps"]) == 2 and math.isnan(log["steps"][1]["loss"]) and not log["ended"]
    assert json.loads(watch.data(path), parse_constant=pytest.fail)["curves"]["val_loss"] == [[2, None]]

    again = watch.Run(path, name="second")
    again.step(loss=1.0)
    again.end()
    log = watch.read(path)
    assert log["start"]["run"] == "second" and len(log["steps"]) == 1 and log["ended"]


def test_a_log_of_only_a_start_line_has_a_page(tmp_path):
    watch.Run(tmp_path / "a.jsonl")
    words, stop = watch.report(watch.read(tmp_path / "a.jsonl"))
    assert words.startswith("Fine (step 0, 0 s)") and not stop
    assert "null /* data */" not in watch.saved_page(tmp_path / "a.jsonl")


def test_saved_page_is_offline_and_escapes_logged_text(tmp_path):
    path = tmp_path / "a.jsonl"
    run = watch.Run(path, np.array([0, 1]), name="</script><script>alert(1)</script>", classes=["<b>", "c"], show=lambda i: "<img src=x onerror=alert(3)>")
    run.step(loss=0.7)
    run.eval(np.array([[0.1, 0.9], [0.9, 0.1]]))
    run.end()
    page = watch.saved_page(path)
    assert page.count("<script>") == page.count("</script>") == 1 and "<img" not in page
    assert not re.search(r"https?:|//[a-z]+\.", page.replace("http://www.w3.org/2000/svg", ""))


def test_thinning_keeps_the_spike_and_the_last_point():
    points = [(n, 100.0 if n == 1234 else 1.0) for n in range(5000)]
    kept = watch.thin(points)
    assert len(kept) <= 2001 and (1234, 100.0) in kept and kept[-1] == (4999, 1.0)


@pytest.mark.parametrize("loss, code", [(1.0, 0), (float("nan"), 1)])
def test_check_exits_1_when_a_stop_alarm_stands(tmp_path, loss, code):
    run = watch.Run(tmp_path / "a.jsonl", steps=1)
    run.step(loss=loss)
    run.end()
    result = subprocess.run([sys.executable, str(SCRIPT), str(run.file.name), "--check"], capture_output=True, text=True)
    assert result.returncode == code and result.stdout.startswith("Broke at step 1:" if code else "Finished")
