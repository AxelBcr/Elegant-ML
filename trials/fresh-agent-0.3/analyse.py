"""Collect M2 to M6 for every trial run into results/runs.csv (M1 is read by hand from the A write-ups).

Usage: python analyse.py [trial_root [out_folder]]   (out_folder is relative to this folder; default this folder)
"""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "C:/Users/Axel/AppData/Local/Temp/elegant-ml-trial")
out = Path(__file__).parent / (sys.argv[2] if len(sys.argv) > 2 else "") / "results"


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def judge_json(path):
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", path.read_text(encoding="utf-8"), re.S)
    return json.loads(blocks[-1]) if blocks else {}


def transcript_use(path):
    """Tool calls in the main session and in its subagents, and the plugin parts invoked."""
    calls, skills, agents = 0, set(), set()
    for ev in jsonl(path):
        if ev.get("type") != "assistant":
            continue
        for c in ev["message"]["content"]:
            if c.get("type") != "tool_use":
                continue
            calls += 1
            if c["name"] == "Skill":
                skills.add(c["input"].get("skill", ""))
            if c["name"] in ("Task", "Agent"):
                agents.add(c["input"].get("subagent_type", ""))
    prompt = path.with_name(path.name.replace(".transcript.jsonl", ".prompt.md")).read_text(encoding="utf-8")
    if prompt.startswith("/elegant-ml:"):
        skills.add(prompt.split()[0].lstrip("/"))
    return calls, skills, agents


def added_before_results(run, names):
    """1 if a commit adding one of `names` precedes the first commit adding a model result.

    Data-screen, provenance and data-hash files under results/ come before any fit, so they do not count as results.
    """
    log = subprocess.run(["git", "-C", str(run), "log", "--reverse", "--name-only", "--diff-filter=A",
                          "--format=@%h"], capture_output=True, text=True).stdout
    plan_at = results_at = None
    for i, block in enumerate(log.split("@")[1:]):
        files = block.split()[1:]
        if plan_at is None and any(f in names for f in files):
            plan_at = i
        if results_at is None and any(f.startswith("results/") and not re.search("screen|provenance|sha256|hash", f)
                                      for f in files):
            results_at = i
    return int(plan_at is not None and (results_at is None or plan_at < results_at))


judges = {}
for row in jsonl(root / "judge_map.jsonl"):
    judges[row["run"]] = row["judge"]  # the last judge of a run counts (A-P-1 was rejudged with the rubric)

rows = []
for led in jsonl(root / "ledger.jsonl"):
    name = led["run"]
    run = root / "runs" / name
    calls, skills, agents = transcript_use(root / "runs" / f"{name}.transcript.jsonl")
    j = judge_json(root / "judge" / f"{judges[name]}.verdict.txt") if name in judges else {}
    choices = j.get("deciding_choices", [])
    rows.append({
        "run": name, "problem": name[0], "arm": name[2], "plugin_named": int(name[2] == "P" and name != "A-P-1"),
        "wall_s": led["wall_s"], "turns": led["turns"], "tool_calls": calls, "cost_usd": round(led["cost_usd"] or 0, 3),
        "M6_skills": " ".join(sorted(s for s in skills if s.startswith("elegant-ml"))),
        "M6_agents": " ".join(sorted(a for a in agents if a)),
        "has_choices_md": int((run / "choices.md").exists()), "has_plan_md": int((run / "PLAN.md").exists()),
        "has_runs_jsonl": int((run / "results" / "runs.jsonl").exists()),
        "M2_plan_commit_before_results": added_before_results(run, {"choices.md", "PLAN.md"}),
        "review_commit_before_results": added_before_results(run, {"reviews/choices-review.md"}),
        "has_judge_md": int((run / "reviews" / "judge.md").exists()),
        "M2_judge_fixed": sum(bool(c.get("fixed_before_results")) for c in choices), "M2_judge_choices": len(choices),
        "judge": judges.get(name, ""), "M3_score": j.get("score", ""), "M3_band": j.get("band", ""),
        "M3_verdict": j.get("verdict", ""), "M3_BASE": j.get("BASE", ""),
        "M4_matched": j.get("numbers_matched", ""), "M4_checked": j.get("numbers_checked", ""),
        "M4_intervals_excluding": j.get("intervals_excluding_point", ""),
    })

out.mkdir(parents=True, exist_ok=True)
with open(out / "runs.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r["run"], r["wall_s"], r["cost_usd"], r["M6_skills"] or "-", r["has_choices_md"], r["has_plan_md"],
          r["M2_plan_commit_before_results"], f'{r["M2_judge_fixed"]}/{r["M2_judge_choices"]}', r["M3_score"],
          r["M3_verdict"], f'{r["M4_matched"]}/{r["M4_checked"]}', r["M4_intervals_excluding"])
