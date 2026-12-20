import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "run_record.py"
KEYS = {"run_id", "part", "command", "started", "finished", "wall_s", "exit_code", "commit", "commit_source", "dirty",
        "choices_sha256", "review_sha256", "data", "host", "cost_usd", "plugin_version"}
OK = [sys.executable, "-c", "print('hi')"]


def run(case, *extra, command=OK):
    return subprocess.run([sys.executable, str(SCRIPT), "--case", str(case), *extra, "--", *command],
                          capture_output=True, text=True)


def git(repo, *args):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=repo, check=True,
                   capture_output=True)


def make_case(tmp_path, committed=True):
    """A case folder inside a temp git repo; choices.md and its review committed unless committed=False."""
    git(tmp_path, "init", "-q")
    case = tmp_path / "cases" / "demo"
    (case / "data").mkdir(parents=True)
    (case / "reviews").mkdir()
    (case / "choices.md").write_text("# choices\n", encoding="utf-8")
    (case / "reviews" / "choices-review.md").write_text("# review\n", encoding="utf-8")
    (case / "data" / "a.csv").write_text("1,2\n", encoding="utf-8")
    if committed:
        git(tmp_path, "add", ".")
        git(tmp_path, "commit", "-qm", "init")
    return case


def records(case):
    return [json.loads(x) for x in (case / "results" / "runs.jsonl").read_text(encoding="utf-8").splitlines()]


def test_refuses_without_choices(tmp_path):
    case = make_case(tmp_path)
    (case / "choices.md").unlink()
    r = run(case)
    assert r.returncode == 2 and "choices.md" in r.stderr
    assert not (case / "results").exists()


def test_refuses_uncommitted_choices(tmp_path):
    case = make_case(tmp_path)
    (case / "choices.md").write_text("# choices\nedited\n", encoding="utf-8")
    r = run(case)
    assert r.returncode == 2 and "uncommitted" in r.stderr
    assert not (case / "results").exists()


def test_refuses_untracked_choices(tmp_path):
    case = make_case(tmp_path, committed=False)
    assert run(case).returncode == 2


def test_refuses_without_committed_review(tmp_path):
    case = make_case(tmp_path)
    (case / "reviews" / "choices-review.md").write_text("# review\nedited\n", encoding="utf-8")
    r = run(case)
    assert r.returncode == 2 and "reviews/choices-review.md has uncommitted changes" in r.stderr
    (case / "reviews" / "choices-review.md").unlink()
    r = run(case)
    assert r.returncode == 2 and "case-judge" in r.stderr
    assert not (case / "results").exists()


def pod_case(tmp_path):
    case = tmp_path / "demo"
    (case / "reviews").mkdir(parents=True)
    (case / "choices.md").write_text("x", encoding="utf-8")
    (case / "reviews" / "choices-review.md").write_text("y", encoding="utf-8")
    return case


def test_refuses_without_git_and_commit(tmp_path):
    case = pod_case(tmp_path)
    r = run(case)
    assert r.returncode == 2 and "--commit" in r.stderr
    assert not (case / "results").exists()


def test_no_git_with_commit_records_null_dirty(tmp_path):
    case = pod_case(tmp_path)
    assert run(case, "--commit", "abc123", "--machine", "pod:7", "--cost-usd", "0.4").returncode == 0
    rec, = records(case)
    assert rec["commit"] == "abc123" and rec["commit_source"] == "arg" and rec["dirty"] is None
    assert rec["host"]["machine"] == "pod:7" and rec["cost_usd"] == 0.4


def test_failing_command_recorded_and_exit_code_returned(tmp_path):
    case = make_case(tmp_path)
    r = run(case, "--part", "base", command=[sys.executable, "-c", "import sys; sys.exit(3)"])
    assert r.returncode == 3
    rec, = records(case)
    assert rec["exit_code"] == 3 and rec["part"] == "base" and rec["run_id"].endswith("-base")


def test_record_keys_and_values(tmp_path):
    case = make_case(tmp_path)
    assert run(case, "--data", str(case / "data" / "a.csv")).returncode == 0
    assert run(case).returncode == 0
    first, second = records(case)
    assert set(first) == KEYS
    assert first["command"] == OK and first["exit_code"] == 0 and first["part"] is None
    assert first["run_id"].endswith("-run") and first["started"].endswith("Z")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()
    assert first["commit"] == head and first["commit_source"] == "git" and first["dirty"] is False
    assert len(first["choices_sha256"]) == 64 and len(first["review_sha256"]) == 64
    assert list(first["data"]) == ["data/a.csv"] and list(second["data"]) == ["data/a.csv"]
    assert set(first["host"]) == {"platform", "cpu", "logical_cpus", "threads", "machine"}
    assert first["host"]["machine"] == "local"


def test_dirty_ignores_results_and_data_but_sees_code(tmp_path):
    case = make_case(tmp_path)
    (case / "data" / "b.csv").write_text("3\n", encoding="utf-8")
    assert run(case).returncode == 0
    assert records(case)[-1]["dirty"] is False  # results/ and data/ are excluded
    (case / "method.py").write_text("x = 1\n", encoding="utf-8")
    assert run(case).returncode == 0
    assert records(case)[-1]["dirty"] is True
