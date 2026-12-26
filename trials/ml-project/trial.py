"""Fresh-agent trial on whole ML projects: run headless agents, judge each delivery blind, collect the grades.

    python trial.py <root> queue <workers> R-N-1 R-P-1 ...   run each name, then judge it (skips what is done)
    python trial.py <root> judge <workers> R-N-1 ...         judge again (a second judge) runs already done
    python trial.py <root> collect <out_folder> R-N-1 ...    write grades.csv, runs.csv and summary.md for these runs
    python trial.py - selftest

A name is <problem>-<arm>-<number>; pilot runs have number 90 and are never collected. <root> is a scratch folder
outside every repository. Two queues at once need different ports: TRIAL_SLOT0=5 moves the second one.
Every child process is pinned to two logical CPUs (Axel's rule for this PC), whatever the number of workers.
"""
import csv
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import psutil

KIT = Path(__file__).resolve().parent
REPO = KIT.parents[1]
CPUS = [6, 7]
RUN_MODEL, JUDGE_MODEL = "claude-sonnet-5-6", "claude-opus-5-6"
RUN_LIMITS = {"minutes": 75, "turns": 200, "usd": 15}
JUDGE_LIMITS = {"minutes": 75, "turns": 250, "usd": 20}
ARMS = {  # plugin: git revision of plugins/elegant-ml to load; command: how the prompt opens; brief: file appended
    "N": {},
    "P": {"plugin": "b5d8a6e", "command": "/elegant-ml:elegant-ml"},
    "B": {"brief": "brief.md"},
    "Q": {"plugin": "e956f8b", "command": "/elegant-ml:ml-project"},
}
TOOLS = ["Read", "Write", "Edit", "Glob", "Grep", "WebFetch", "WebSearch", "TodoWrite", "Task", "Agent", "Skill"] + [
    f"Bash({c}:*)" for c in ("uv uvx python git curl ls mkdir cat head tail wc sha256sum unzip find grep cp mv rm echo "
                             "sed awk sort diff touch sleep test cd bash sh kill taskkill netstat timeout date export "
                             "printf tee tr cut seq uniq true env xargs tasklist").split()
] + ["Bash(pwd)", "BashOutput", "KillShell"]
lock = threading.Lock()


def append(path, row):
    with lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def snapshot(root, rev):
    dst = root / "plugins" / rev
    with lock:
        if not dst.exists():
            tar = subprocess.run(["git", "-C", str(REPO), "archive", f"{rev}:plugins/elegant-ml"], capture_output=True,
                                 check=True).stdout
            dst.mkdir(parents=True)
            subprocess.run(["tar", "-x"], cwd=dst, input=tar, check=True)
    return dst


def claude(cwd, prompt, model, limits, transcript, plugin=None):
    """One headless session. Whatever it leaves running (a service, a loop) is killed when it ends."""
    cmd = [shutil.which("claude"), "-p", "--model", model, "--setting-sources", "project",
           *(["--plugin-dir", str(plugin)] if plugin else []),
           "--permission-mode", "acceptEdits", "--max-turns", str(limits["turns"]),
           "--max-budget-usd", str(limits["usd"]), "--output-format", "stream-json", "--verbose",
           "--no-session-persistence", "--allowedTools", *TOOLS]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE", "VIRTUAL_ENV"))}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               PYTHONUTF8="1")
    start, seen, timed_out = time.time(), {}, False
    with open(transcript, "wb") as out, open(f"{transcript}.stderr", "wb") as err:
        p = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=out, stderr=err, env=env)
        p.stdin.write(prompt.encode("utf-8"))
        p.stdin.close()
        while p.poll() is None:
            try:
                seen.update({c.pid: c for c in psutil.Process(p.pid).children(recursive=True)})
            except psutil.NoSuchProcess:
                pass
            if time.time() - start > limits["minutes"] * 60:
                timed_out = True
                p.kill()
            time.sleep(1)
    for c in seen.values():
        try:
            if c.is_running():  # psutil compares the creation time, so a reused pid is left alone
                c.kill()
        except psutil.Error:
            pass
    res = next((e for e in reversed(read_events(transcript)) if e.get("type") == "result"), {})
    return {"start": datetime.fromtimestamp(start, timezone.utc).isoformat(timespec="seconds"),
            "wall_s": round(time.time() - start), "timed_out": timed_out, "exit": p.returncode,
            "subtype": res.get("subtype"), "is_error": res.get("is_error"), "turns": res.get("num_turns"),
            "cost_usd": res.get("total_cost_usd"), "models": sorted(res.get("modelUsage", {}))}, res.get("result") or ""


def read_events(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8").stdout


def rmtree(path):
    def writable(fn, p, _):  # git marks its objects read-only on Windows
        os.chmod(p, 0o700)
        fn(p)
    if path.exists():
        shutil.rmtree(path, onexc=writable)


def problem_text(name):
    return next((KIT / "problems").glob(f"{name[0]}-*.md")).read_text(encoding="utf-8")


def stopped(r):
    """The machine or the service ended the run before any of its limits: it is replaced under a new number."""
    return not r["timed_out"] and (r["subtype"] is None or
                                   bool(r["is_error"]) and not r["subtype"].startswith("error_max_"))


def run(root, name, slot):
    if any(r["run"] == name for r in jsonl(root / "ledger.jsonl")):
        return
    arm = ARMS[name.split("-")[1]]
    # `uv init` names the project after its folder and the clone is judged blind: the folder says nothing of the run
    folder = root / "work" / f"{random.randrange(16**8):08x}" / "delivery"
    if (root / "runs" / f"{name}.prompt.md").exists():
        raise FileExistsError(name)
    (root / "runs").mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True)
    git(folder, "init", "-q")
    git(folder, "config", "user.name", "trial-agent")
    git(folder, "config", "user.email", "trial@localhost")
    git(folder, "commit", "-q", "--allow-empty", "-m", "start")
    prompt = problem_text(name) + (KIT / "common.md").read_text(encoding="utf-8").replace(
        "__PORTS__", f"{8100 + 10 * slot} to {8109 + 10 * slot}")
    if "command" in arm:
        prompt = f"{arm['command']}\n\n{prompt}"
    if "brief" in arm:
        prompt += "\n" + (KIT / arm["brief"]).read_text(encoding="utf-8")
    (root / "runs" / f"{name}.prompt.md").write_text(prompt, encoding="utf-8")
    row, _ = claude(folder, prompt, RUN_MODEL, RUN_LIMITS, root / "runs" / f"{name}.jsonl",
                    snapshot(root, arm["plugin"]) if "plugin" in arm else None)
    row = {"run": name, "folder": str(folder), **row, "uncommitted": len(git(folder, "status", "--porcelain").splitlines()), **size(folder)}
    append(root / "ledger.jsonl", row)
    rmtree(folder / ".venv")
    print("run", json.dumps(row), flush=True)


def size(folder):
    """What the delivery weighs: lines of Python, words of documentation, files, direct dependencies."""
    files = [folder / f for f in git(folder, "ls-files").splitlines()]
    lines = sum(len(f.read_text(encoding="utf-8", errors="replace").splitlines()) for f in files
                if f.suffix == ".py" and f.exists())
    words = sum(len(f.read_text(encoding="utf-8", errors="replace").split()) for f in files
                if f.suffix == ".md" and f.exists())
    toml = folder / "pyproject.toml"
    try:
        deps = len(tomllib.loads(toml.read_text(encoding="utf-8")).get("project", {}).get("dependencies", []))
    except (OSError, ValueError):
        deps = None
    return {"files": len(files), "py_lines": lines, "md_words": words, "dependencies": deps}


def grades(text, once=False):
    """The last json block of a judge's answer: {item: {"grade": 0|1|2|"NA", "why": ...}}, or None.

    NA is accepted on exactly the "runs again" items of a one-off problem, so that no judge can raise a score with it.
    """
    for block in reversed(re.findall(r"```json\s*(.*?)```", text, re.S)):
        try:
            items = json.loads(block)["items"]
        except (ValueError, KeyError, TypeError):
            continue
        if (set(items) == set(ITEMS) and all(v.get("grade") in (0, 1, 2, "NA") for v in items.values())
                and {i for i, v in items.items() if v["grade"] == "NA"} == (AGAIN if once else set())):
            return items
    return None


def judge(root, name, slot):
    jid = f"j{random.randrange(16**8):08x}"
    base = root / "judge" / jid
    base.mkdir(parents=True)
    src = next(r["folder"] for r in jsonl(root / "ledger.jsonl") if r["run"] == name)
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", "-c", "core.logAllRefUpdates=false", src,
                    str(base / "delivery")], check=True)
    git(base / "delivery", "remote", "remove", "origin")
    notes = next((KIT / "judge-notes").glob(f"{name[0]}-*.md")).read_text(encoding="utf-8")
    prompt = (KIT / "judge.md").read_text(encoding="utf-8")
    for key, value in {"__PORTS__": f"{8300 + 10 * slot} to {8309 + 10 * slot}", "__PROBLEM__": problem_text(name),
                       "__NOTES__": notes, "__CHECKLIST__": (KIT / "CHECKLIST.md").read_text(encoding="utf-8")}.items():
        prompt = prompt.replace(key, value)
    row, text = claude(base / "delivery", prompt, JUDGE_MODEL, JUDGE_LIMITS, base / "transcript.jsonl")
    (base / "verdict.md").write_text(text, encoding="utf-8")
    row = {"judge": jid, "run": name, **row, "items": grades(text, once=name[0] == "S")}
    append(root / "judges.jsonl", row)
    rmtree(base / "delivery")
    print("judge", name, jid, row["wall_s"], row["cost_usd"], score(row["items"]) if row["items"] else "NO GRADES", flush=True)


def score(items):
    """(met, applicable): an item is met at grade 2; NA leaves the count."""
    kept = [v["grade"] for v in items.values() if v["grade"] != "NA"]
    return sum(g == 2 for g in kept), len(kept)


def queue(root, workers, names, judge_only=False):
    psutil.Process().cpu_affinity(CPUS)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    slot0 = int(os.environ.get("TRIAL_SLOT0", 0))
    slots = list(range(slot0, slot0 + workers))

    def one(name):
        with lock:
            slot = slots.pop()
        try:
            if not judge_only:
                run(root, name, slot)
                if any(r["run"] == name and stopped(r) for r in jsonl(root / "ledger.jsonl")):
                    print("STOPPED by the machine or the service, to replace:", name, flush=True)
                    return
            for _ in range(2):  # a judge that dies or answers without valid grades is replaced once
                done = [j for j in jsonl(root / "judges.jsonl") if j["run"] == name and j["items"]]
                if done and not judge_only:
                    break
                judge(root, name, slot)
                if judge_only:
                    break
        except Exception as e:  # one broken run must leave the others going
            print("FAILED", name, repr(e), flush=True)
        finally:
            with lock:
                slots.append(slot)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, names))
    print("queue done", flush=True)


def first_judges(root):
    out = {}
    for j in jsonl(root / "judges.jsonl"):
        if j["items"]:
            out.setdefault(j["run"], []).append(j)
    return out


T95 = dict(enumerate((12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
                      2.160, 2.145, 2.131, 2.120), 1))


def interval(a, b):
    """95% Student interval of mean(a) - mean(b), variance pooled inside each problem and arm.

    a and b: {problem: [share per run]}. A bootstrap of 3 runs per cell is too narrow (6% false positives for 2.5%).
    """
    cells = [*a.values(), *b.values()]
    df = sum(len(v) - 1 for v in cells)
    if not df:
        return -math.inf, math.inf
    var = sum(statistics.variance(v) * (len(v) - 1) for v in cells if len(v) > 1) / df
    half = T95.get(df, 2.110) * math.sqrt(var * sum(1 / len(v) for v in cells)) / len(a)
    d = statistics.fmean(map(statistics.fmean, a.values())) - statistics.fmean(map(statistics.fmean, b.values()))
    return d - half, d + half


def collect(root, out, names):
    ledger = {r["run"]: r for r in jsonl(root / "ledger.jsonl")}
    judges = {n: js for n, js in first_judges(root).items() if n in names}
    bad = [n for n in names if n not in judges or n not in ledger or stopped(ledger[n])]
    if not names or bad:
        sys.exit(f"name the runs to collect; without grades, or stopped: {bad}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "grades.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "problem", "arm", "judge", "rank", "item", "grade", "why"])
        for name, js in sorted(judges.items()):
            for rank, j in enumerate(js, 1):
                for item in ITEMS:
                    w.writerow([name, name[0], name.split("-")[1], j["judge"], rank, item, j["items"][item]["grade"],
                                " ".join(str(j["items"][item].get("why", "")).split())])
    with open(out / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = ["wall_s", "timed_out", "exit", "subtype", "turns", "cost_usd", "uncommitted", "files", "py_lines",
                "md_words", "dependencies"]
        w.writerow(["run", "met", "applicable", *keys, "judge_cost_usd"])
        for name, js in sorted(judges.items()):
            w.writerow([name, *score(js[0]["items"]), *(ledger[name].get(k) for k in keys),
                        round(sum(j["cost_usd"] or 0 for j in js), 2)])
    arms = sorted({n.split("-")[1] for n in judges})
    lines = ["| Item | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for item in ITEMS:
        cells = []
        for a in arms:
            g = [js[0]["items"][item]["grade"] for n, js in judges.items() if n.split("-")[1] == a]
            g = [x for x in g if x != "NA"]
            cells.append(f"{sum(x == 2 for x in g)}/{len(g)} ({sum(x == 1 for x in g)} in part)")
        lines.append(f"| {item} {ITEMS[item]} | " + " | ".join(cells) + " |")
    shares = {a: {} for a in arms}
    for n, js in judges.items():
        met, total = score(js[0]["items"])
        shares[n.split("-")[1]].setdefault(n[0], []).append(met / total)
    lines += ["", "| Arm | Runs | Mean share met | Per problem |", "|---|---|---|---|"]
    for a in arms:
        per = {p: statistics.fmean(v) for p, v in sorted(shares[a].items())}
        lines.append(f"| {a} | {sum(map(len, shares[a].values()))} | {statistics.fmean(per.values()):.0%} | "
                     + ", ".join(f"{p} {v:.0%}" for p, v in per.items()) + " |")
    lines += ["", "| Difference | Points | 95% interval |", "|---|---|---|"]
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            both = shares[a].keys() & shares[b].keys()
            x, y = {p: shares[a][p] for p in sorted(both)}, {p: shares[b][p] for p in sorted(both)}
            if both:
                d = statistics.fmean(map(statistics.fmean, x.values())) - statistics.fmean(map(statistics.fmean, y.values()))
                lo, hi = interval(x, y)
                lines.append(f"| {a} minus {b} | {100 * d:+.0f} | {100 * lo:+.0f} to {100 * hi:+.0f} |")
    read_only = {a: sum(str(v.get("why", "")).lower().startswith("read only") for n, js in judges.items()
                        if n.split("-")[1] == a for v in js[0]["items"].values()) for a in arms}
    lines += ["", "Grades given without a test (\"read only\"): " + ", ".join(f"{a} {n}" for a, n in read_only.items())]
    pairs = [(js[0]["items"][i]["grade"], js[1]["items"][i]["grade"]) for js in judges.values() if len(js) > 1 for i in ITEMS]
    if pairs:
        lines += ["", f"Two judges on the same delivery: {sum((a == 2) == (b == 2) for a, b in pairs)} of {len(pairs)} "
                      "items get the same met or missed."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def selftest():
    good = {i: {"grade": 2, "why": "x"} for i in ITEMS}
    text = "talk\n```json\n" + json.dumps({"items": good}) + "\n```\n"
    assert grades(text) == good and score(good) == (len(ITEMS), len(ITEMS))
    first = next(iter(ITEMS))
    assert grades(text.replace(f'"{first}"', '"ZZ"')) is None, "a missing item is refused"
    assert score({**good, first: {"grade": "NA"}}) == (len(ITEMS) - 1, len(ITEMS) - 1)
    assert score({**good, first: {"grade": 1}})[0] == len(ITEMS) - 1
    na = {i: {"grade": "NA" if i in AGAIN else 2} for i in ITEMS}
    text = "```json\n" + json.dumps({"items": na}) + "\n```"
    assert grades(text, once=True) == na and grades(text) is None, "NA only where the problem allows it"
    lo, hi = interval({"R": [.9, .8, .9]}, {"R": [.5, .4, .5]})
    assert 0.25 < lo < 0.4 < hi < 0.55
    limits = {"timed_out": False, "subtype": "error_max_turns", "is_error": True}
    assert not stopped(limits) and stopped({**limits, "subtype": None}) and stopped({**limits, "subtype": "success"})
    print("selftest ok,", len(ITEMS), "items,", len(AGAIN), "of them for a model that runs again")


# The items of the frozen checklist, read from its table so that the two cannot drift apart.
TABLE = (KIT / "CHECKLIST.md").read_text(encoding="utf-8")
ITEMS = dict(re.findall(r"^\| ([A-Z]\d) \| ([^|]+?) \|", TABLE, re.M))
AGAIN = set(re.findall(r"^\| ([A-Z]\d) \|[^|]+\|[^|]+\| runs again \|", TABLE, re.M))

if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    if sys.argv[2] == "selftest":
        selftest()
        sys.exit()
    root_arg = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "collect":
        collect(root_arg, Path(sys.argv[3]), sys.argv[4:])
    else:
        queue(root_arg, int(sys.argv[3]), sys.argv[4:], judge_only=sys.argv[2] == "judge")
