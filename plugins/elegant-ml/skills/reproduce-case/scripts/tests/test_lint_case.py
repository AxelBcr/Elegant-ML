import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lint_case  # noqa: E402

README = """---
title: "Demo"
slug: demo
status: reproduced
domain: testing
problem: "p"
sources:
  - arXiv:1
data:
  - name: d
score_claimed: 11/14
score_verified: 12/14   # judge pass
updated: 2026-12-20
rubric: 0.2.0
plugin_version: 0.3.1
---

# Demo

## At a glance

- **Verdict**: reproduced (elegant)
- **Score**: verified 12/14; rubric 0.2.0
- **Deciding choice**: the loss; flips if L1 (argued)
- **Regime**: 1k rows, 1 CPU, 5 min
- **Main failure**: none
- **Checks**: script clean 2026-12-20; judge none

## Results

The error is 0.1234 [0.1000, 0.1500] on the held-out split, see `results/metrics.json`.
The source reports 0.9876 for the same quantity.
"""

RECORD = {"run_id": "20261220T100000Z-run", "exit_code": 0, "dirty": False}


def make_case(tmp_path, readme=README, runs=True, choices="# choices\n", review="# review\n", judge=True):
    case = tmp_path / str(len(list(tmp_path.iterdir()))) / "demo"  # fresh folder per call, named like the slug
    (case / "results").mkdir(parents=True)
    (case / "reviews").mkdir()
    (case / "README.md").write_bytes(readme.encode())
    (case / "results" / "metrics.json").write_text('{"err": 0.12341, "lo": 0.1, "hi": 0.15, "n": 100}')
    if review is not None:
        (case / "reviews" / "choices-review.md").write_bytes(review.encode())
    if judge:
        (case / "reviews" / "judge.md").write_text("# verified pass\n")
    if choices is not None:
        (case / "choices.md").write_bytes(choices.encode())
        if runs:
            rec = dict(RECORD, choices_sha256=hashlib.sha256(choices.encode()).hexdigest(),
                       review_sha256=hashlib.sha256(review.encode()).hexdigest() if review is not None else None)
            (case / "results" / "runs.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    return case


def lint(case, capsys):
    rep = lint_case.lint(str(case))
    return rep, capsys.readouterr().out


def test_clean_non_legacy_case_passes(tmp_path, capsys):
    rep, out = lint(make_case(tmp_path), capsys)
    assert (rep.errors, rep.warns) == (0, 0), out


def test_card_label_out_of_order(tmp_path, capsys):
    swapped = README.replace("- **Regime**: 1k rows, 1 CPU, 5 min\n- **Main failure**: none\n",
                             "- **Main failure**: none\n- **Regime**: 1k rows, 1 CPU, 5 min\n")
    rep, out = lint(make_case(tmp_path, swapped), capsys)
    assert rep.errors == 1 and "out of order" in out


def test_card_missing_label_and_section(tmp_path, capsys):
    rep, out = lint(make_case(tmp_path, README.replace("- **Checks**: script clean 2026-12-20; judge none\n", "")), capsys)
    assert rep.errors == 1 and "**Checks** is missing" in out
    rep, out = lint(make_case(tmp_path, README.replace("## At a glance", "## Summary")), capsys)
    assert "`## At a glance` is missing" in out


def test_card_disagrees_with_front_matter(tmp_path, capsys):
    bad = README.replace("reproduced (elegant)", "partly-reproduced (x)").replace("verified 12/14", "verified 10/14") \
        .replace("rubric 0.2.0\n- **Deciding", "rubric 0.1.1\n- **Deciding")
    rep, out = lint(make_case(tmp_path, bad), capsys)
    assert "Verdict status" in out and "Score verified" in out and "Score rubric" in out
    assert rep.errors == 3


def test_card_claimed_required_when_scores_differ_by_two(tmp_path, capsys):
    bad = README.replace("score_claimed: 11/14", "score_claimed: 9/14")
    rep, out = lint(make_case(tmp_path, bad), capsys)
    assert rep.errors == 1 and "claimed" in out
    ok = bad.replace("verified 12/14;", "verified 12/14; claimed 9/14;")
    assert lint(make_case(tmp_path, ok), capsys)[0].errors == 0


def test_missing_results_file_is_error_and_placeholders_are_skipped(tmp_path, capsys):
    bad = README + "\nSee `results/ghost.json`, `results/metrics_<part>.json` and `results/*.json`.\n"
    rep, out = lint(make_case(tmp_path, bad), capsys)
    assert rep.errors == 1 and "results/ghost.json" in out
    # URLs are skipped; a legacy case only warns
    url = README + "\nSee https://x.org/a/results/ghost2.json and (https://x.org) results/ghost3.json.\n"
    assert "ghost2" not in lint(make_case(tmp_path, url), capsys)[1]
    legacy = bad.replace("plugin_version: 0.3.1\n", "")
    rep, out = lint(make_case(tmp_path, legacy, runs=False, choices=None), capsys)
    assert rep.errors == 0 and "WARN demo:" in out and "results/ghost.json" in out


def test_choices_missing_changed_and_no_clean_run(tmp_path, capsys):
    rep, out = lint(make_case(tmp_path, choices=None), capsys)
    assert "choices.md is missing" in out and "no record with exit_code 0 and dirty false" in out
    case = make_case(tmp_path)
    (case / "choices.md").write_bytes(b"# edited after the run\n")
    rep, out = lint(case, capsys)
    assert rep.errors == 1 and "run 20261220T100000Z-run: choices.md changed after that run" in out
    rep, out = lint(make_case(tmp_path, runs=False), capsys)
    assert rep.errors == 1 and "no record" in out
    dirty = make_case(tmp_path)
    rec = json.loads((dirty / "results" / "runs.jsonl").read_text())
    (dirty / "results" / "runs.jsonl").write_text(json.dumps(dict(rec, dirty=True)) + "\n")
    assert lint(dirty, capsys)[0].errors == 1


def test_pod_run_without_git_counts_as_clean_only_with_commit_source_arg(tmp_path, capsys):
    case = make_case(tmp_path)
    path = case / "results" / "runs.jsonl"
    rec = json.loads(path.read_text())
    path.write_text(json.dumps(dict(rec, dirty=None, commit_source="arg")) + "\n")
    assert lint(case, capsys)[0].errors == 0
    path.write_text(json.dumps(dict(rec, dirty=None, commit_source="git")) + "\n")
    assert lint(case, capsys)[0].errors == 1


def test_review_and_judge_required_from_0_3_1(tmp_path, capsys):
    rep, out = lint(make_case(tmp_path, review=None), capsys)
    assert rep.errors == 1 and "reviews/choices-review.md is missing" in out
    case = make_case(tmp_path)
    (case / "reviews" / "choices-review.md").write_bytes(b"# review edited after the run\n")
    rep, out = lint(case, capsys)
    assert rep.errors == 1 and "reviews/choices-review.md changed after that run" in out
    case = make_case(tmp_path)
    path = case / "results" / "runs.jsonl"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), review_sha256=None)) + "\n")
    rep, out = lint(case, capsys)
    assert rep.errors == 1 and "no choices review on record" in out
    rep, out = lint(make_case(tmp_path, judge=False), capsys)
    assert rep.errors == 1 and "reviews/judge.md is missing" in out
    planned = README.replace("status: reproduced", "status: planned").replace("reproduced (elegant)", "planned (n/a)")
    assert lint(make_case(tmp_path, planned, runs=False, review=None, judge=False), capsys)[0].errors == 0
    v030 = README.replace("plugin_version: 0.3.1", "plugin_version: 0.3.0")
    assert lint(make_case(tmp_path, v030, review=None, judge=False), capsys)[0].errors == 0


def test_legacy_case_skips_choices_checks_with_one_warning(tmp_path, capsys):
    legacy = README.replace("plugin_version: 0.3.1\n", "")
    rep, out = lint(make_case(tmp_path, legacy, runs=False, choices=None), capsys)
    assert rep.errors == 0 and rep.warns == 1 and "legacy case" in out


def test_planned_case_needs_no_run_and_pending_judge_warns(tmp_path, capsys):
    planned = README.replace("status: reproduced", "status: planned").replace("reproduced (elegant)", "planned (n/a)")
    assert lint(make_case(tmp_path, planned, runs=False), capsys)[0].errors == 0
    pending = README.replace("score_verified: 12/14", "score_verified: n/a").replace("verified 12/14", "verified n/a")
    rep, out = lint(make_case(tmp_path, pending), capsys)
    assert rep.errors == 0 and "judge pass pending" in out


def test_bad_front_matter_values(tmp_path, capsys):
    bad = README.replace("slug: demo", "slug: other").replace("status: reproduced", "status: done") \
        .replace("score_claimed: 11/14", "score_claimed: 11").replace("rubric: 0.2.0\n", "")
    rep, out = lint(make_case(tmp_path, bad), capsys)
    for frag in ("differs from the folder name", "status 'done'", "score_claimed '11'", "`rubric` is missing"):
        assert frag in out


def test_interval_excluding_its_point_warns(tmp_path, capsys):
    bad = README.replace("0.1234 [0.1000, 0.1500]", "0.2000 [0.1000, 0.1500]")
    rep, out = lint(make_case(tmp_path, bad), capsys)
    assert "interval excludes its point value: '0.2000 [0.1000, 0.1500]'" in out
    table = README + "\n| C6 | +0.0072 | [+0.0096, +0.0205] | -0.0061 | [-0.2, 0.1] |\n"
    assert "'+0.0072 | [+0.0096, +0.0205]'" in lint(make_case(tmp_path, table), capsys)[1]
    reversed_ = README.replace("[0.1000, 0.1500]", "[0.1500, 0.1000]")
    assert "lo > hi" in lint(make_case(tmp_path, reversed_), capsys)[1]


def test_untraced_number_warns_and_published_values_are_skipped(tmp_path, capsys):
    bad = README.replace("1k rows, 1 CPU, 5 min", "gap 0.4567 and rate 56.78 %") \
        .replace("- **Main failure**: none", "- **Main failure**: the source reports 0.7777")
    rep, out = lint(make_case(tmp_path, bad), capsys)
    assert "number 0.4567 matches no number in results/" in out
    assert "56.78" in out and "0.7777" not in out and "0.9876" not in out
    # numbers outside the card (Results section) are not traced
    outside = README + "\nThe gap is 0.4567.\n"
    assert "0.4567" not in lint(make_case(tmp_path, outside), capsys)[1]
    assert "0.1234" not in out  # 0.12341 rounds to 0.1234
