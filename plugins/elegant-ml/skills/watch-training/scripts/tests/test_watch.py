import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "watch.py"
sys.path.insert(0, str(SCRIPT.parent))

import watch  # noqa: E402


def a_log(steps=100, evals=20, ended=True, start=None, **curves):
    """A healthy log of 100 steps, one per second; each curve given is a function of the step."""
    healthy = {
        "loss": lambda n: 2.3 * math.exp(-n / 25),
        "grad_norm": lambda n: 1.0,
        "lr": lambda n: 0.1,
        "train_loss": lambda n: 2.3 * math.exp(-n / 25),
        "val_loss": lambda n: 2.5 * math.exp(-n / 30),
        "val_error": lambda n: 0.9 * math.exp(-n / 30),
        "time": lambda n: float(n),
    }
    value = healthy | curves
    log = {"start": {"steps": 100, "classes": 10, "rival": {"name": "r", "val_error": 0.05}, "time": 0.0} | (start or {})}
    log["steps"] = [
        {"step": n, "examples": 32 * n} | {k: value[k](n) for k in ("time", "loss", "grad_norm", "lr")}
        for n in range(1, steps + 1)
    ]
    log["evals"] = [
        {"step": n} | {k: value[k](n) for k in ("time", "train_loss", "val_loss", "val_error")}
        for n in range(100 // evals, steps + 1, 100 // evals)
    ]
    return log | {"ended": ended, "now": value["time"](steps) + 1}


SICK = {
    "not_finite": {"loss": lambda n: math.nan if n >= 50 else 1.0},
    "loss_grew": {"loss": lambda n: 2.3 if n < 50 else 9.0},
    "odd_start": {"loss": lambda n: 12 * math.exp(-n / 5)},
    "gradient_jump": {"grad_norm": lambda n: 50.0 if n == 60 else 1.0},
    "overfitting": {"val_loss": lambda n: 1 + abs(n - 30) / 50},
    "no_progress": {"loss": lambda n: 2.3},
    "rate_collapsed": {"lr": lambda n: 0.1 if n < 40 else 1e-5},
    "slower": {"time": lambda n: n if n < 50 else 50 + 4.0 * (n - 50)},
    "too_good": {"val_error": lambda n: 0.001},
}


def test_a_healthy_run_raises_no_alarm():
    assert watch.alarms(a_log()) == []


@pytest.mark.parametrize("rule", SICK)
def test_each_alarm_fires_on_its_fault(rule):
    assert rule in [alarm["rule"] for alarm in watch.alarms(a_log(**SICK[rule]))]


def test_healthy_twins_stay_quiet():
    warmup_and_cosine = {"lr": lambda n: 0.01 * n if n < 10 else 0.05 * (1 + math.cos(math.pi * n / 100))}
    noisy_gradient = {"grad_norm": lambda n: 1 + n % 3}
    converged = {"loss": lambda n: max(0.1, 2.3 - n / 20)}
    for twin in (warmup_and_cosine, noisy_gradient, converged):
        assert watch.alarms(a_log(**twin)) == []


def test_silence_is_an_alarm_until_the_run_ends():
    assert watch.alarms(a_log(steps=60, ended=False)) == []
    dead = a_log(steps=60, ended=False) | {"now": 500.0}
    assert [alarm["rule"] for alarm in watch.alarms(dead)] == ["silent"]
    assert watch.alarms(dead | {"ended": True}) == []


def test_an_alarm_passes_once_an_evaluation_is_clean():
    log = a_log(ended=False, **SICK["gradient_jump"])
    words, stop = watch.report(log)
    state, jump = words.splitlines()
    assert state.startswith("Fine (") and not stop
    assert jump == "  Look: gradient jump at step 60, passed. Check that batch, clip the gradient"


def test_an_alarm_that_comes_back_is_dated_by_its_return():
    log = a_log(loss=lambda n: math.nan if n == 20 or n >= 70 else 1.0)
    [alarm] = [alarm for alarm in watch.alarms(log) if alarm["rule"] == "not_finite"]
    assert alarm["stretches"] == [[20, 25], [70, None]]
    assert watch.report(log)[0].startswith("Broke at step 70:")


@pytest.mark.parametrize(
    "start, curves, words",
    [
        ({}, {}, "Finished, ahead of r: 3.21% against 5%"),
        ({"rival": {"name": "r", "val_error": 0.0111}}, {}, "Finished, behind r: 3.21% against 1.11%"),
        ({}, {"val_error": lambda n: 0.05}, "Finished, level with r: 5% against 5%"),
        ({"rival": None}, {}, "Finished: 3.21% error, no rival given"),
        ({}, SICK["overfitting"], "Finished, look: overfitting. Keep the best checkpoint, add data"),
        (
            {},
            SICK["not_finite"],
            "Broke at step 50: NaN or infinite. Check the data of that batch",
        ),
    ],
)
def test_a_finished_run_gets_a_verdict(start, curves, words):
    log = a_log(start=start, **curves)
    assert watch.state(log, watch.alarms(log))[1] == words


def test_a_broken_run_whose_process_died_is_over():
    log = a_log(ended=False, **SICK["not_finite"])
    assert watch.report(log)[0].startswith("Stop: NaN or infinite.")
    assert watch.report(log | {"now": 500.0})[0].startswith("Broke at step 50:")


def test_an_example_is_dated_by_the_start_of_its_stay():
    log = a_log(evals=4)
    for e, ids in zip(log["evals"], (["a", "b"], ["a"], ["a", "b"], ["a", "b"])):
        e["worst"] = [{"id": i} for i in ids]
    assert [(x["id"], x["since"]) for x in watch.view(log)["worst"][-1]["examples"]] == [("a", 25), ("b", 75)]


def test_another_run_is_placed_at_equal_examples_seen():
    twice_the_batch = a_log()
    for step in twice_the_batch["steps"]:
        step["examples"] *= 2
    assert [at for at, _ in watch.beside(a_log(), twice_the_batch)][:2] == [10, 20]


def test_runs_scored_on_different_examples_are_refused(tmp_path):
    for name, error in (("a", 0.01), ("b", 0.02)):
        watch.Run(tmp_path / f"{name}.jsonl", rival={"name": "r", "val_error": error}).end()
    command = [sys.executable, str(SCRIPT), str(tmp_path / "a.jsonl"), "--save", str(tmp_path / "a.html")]
    refused = subprocess.run([*command, "--against", str(tmp_path / "b.jsonl")], capture_output=True, text=True)
    assert refused.returncode == 2 and "scored on other examples" in refused.stderr and not (tmp_path / "a.html").exists()


def test_numbers_read_as_on_the_page():
    assert [watch.shown(v, percent=True) for v in (0, 0.0306, 0.05, 0.3125, 1)] == ["0%", "3.06%", "5%", "31.3%", "100%"]
    assert [watch.shown(v) for v in (0.012088, 2.0, 12345)] == ["0.0121", "2", "12,300"]


def test_standing_alarms_come_first():
    log = a_log(loss=lambda n: 9.0 if 50 < n < 58 else 2.3)
    assert [(alarm["rule"], alarm["stands"]) for alarm in watch.alarms(log)] == [("no_progress", True), ("loss_grew", False)]


class Scalar:
    """Stands for a numpy or torch whole number."""

    def item(self):
        return 3


def test_log_round_trip_with_nan_and_a_cut_last_line(tmp_path):
    path = tmp_path / "runs" / "a.jsonl"
    run = watch.Run(path, steps=3, classes=10)
    run.step(loss=2.3, examples=32)
    run.step(loss=float("nan"), grad_norm=float("inf"), examples=64)
    run.eval(val_loss=-math.inf, worst=[{"id": 1, "truth": 0, "said": Scalar(), "sure": float("nan")}])
    with path.open("a") as file:
        file.write('{"event":"step","step":3,"lo')
    strict = [json.loads(line, parse_constant=pytest.fail) for line in path.read_text().splitlines()[:-1]]
    assert strict[2]["loss"] == "nan" and strict[2]["grad_norm"] == "inf" and strict[3]["val_loss"] == "-inf"

    log = watch.read(path)
    assert len(log["steps"]) == 2 and math.isnan(log["steps"][1]["loss"]) and not log["ended"]
    assert json.loads(watch.data(path), parse_constant=pytest.fail)["curves"]["val_loss"] == [[2, None]]
    [example] = watch.examples(log["evals"][0])
    assert example["truth"] == "0" and example["said"] == "3" and example["sure"] is None

    again = watch.Run(path, name="second")
    again.step(loss=1.0)
    again.end()
    log = watch.read(path)
    assert log["start"]["run"] == "second" and len(log["steps"]) == 1 and log["ended"]


def test_a_log_of_only_a_start_line_has_a_page(tmp_path):
    watch.Run(tmp_path / "a.jsonl")
    assert watch.report(watch.read(tmp_path / "a.jsonl")) == ("Fine (step 0, 0 s)", False)
    assert "null /* data */" not in watch.saved_page(tmp_path / "a.jsonl")


def test_saved_page_is_offline_and_escapes_logged_text(tmp_path):
    path = tmp_path / "a.jsonl"
    run = watch.Run(path, name="</script><script>alert(1)</script>", classes=2)
    run.step(loss=0.7)
    run.eval(val_error=0.5, worst=[{"id": 1, "truth": "<script>alert(2)</script>", "said": "<img src=x onerror=alert(3)>"}])
    run.end()
    page = watch.saved_page(path)
    assert page.count("<script>") == page.count("</script>") == 1 and "<img" not in page
    assert not re.search(r"https?:|//[a-z]+\.", page)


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
    assert result.returncode == code and result.stdout.startswith("Broke at step 1:" if code else "Finished (")
