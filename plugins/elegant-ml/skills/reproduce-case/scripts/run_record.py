"""Run a command and append one record to cases/<slug>/results/runs.jsonl.

Usage:
    python run_record.py --case cases/<slug> [--part base] [--machine local|pod:<id>] [--cost-usd 0.42]
        [--commit <sha>] [--data <file> ...] -- <command> [args ...]

The command runs in the current directory with inherited stdio. Its exit code is recorded and returned, so a failed
run is still on the record. Refusals (exit 2, nothing run): choices.md or reviews/choices-review.md missing, or
either with uncommitted changes in git; no git and no --commit. Record keys: see the 0.3.0 contract (run_id, part,
command, started, finished, wall_s, exit_code, commit, commit_source ("arg" when --commit was given, else "git"),
dirty, choices_sha256, data, host, cost_usd, plugin_version), plus review_sha256 since 0.3.1.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PLUGIN_JSON = Path(__file__).resolve().parents[3] / ".claude-plugin" / "plugin.json"
REVIEW = "reviews/choices-review.md"
FROZEN = {
    "choices.md": "write and commit choices.md before the first run",
    REVIEW: "have choices.md reviewed by an independent agent (case-judge, choices review), save its report there "
            "and commit it before the first run",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(case: Path, *args: str) -> str | None:
    """Stdout of a git command run in the case folder, or None when git or the repository is missing."""
    try:
        r = subprocess.run(["git", "-C", str(case), *args], capture_output=True, text=True)
    except OSError:
        return None
    return r.stdout if r.returncode == 0 else None


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def plugin_version() -> str | None:
    try:
        return json.loads(PLUGIN_JSON.read_text(encoding="utf-8")).get("version")
    except (OSError, ValueError):
        return None


def main(argv: list[str]) -> int:
    if "--" not in argv:
        print("run_record: give the command after `--`", file=sys.stderr)
        return 2
    cut = argv.index("--")
    command = argv[cut + 1:]
    if not command:
        print("run_record: empty command after `--`", file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(prog="run_record.py")
    ap.add_argument("--case", required=True)
    ap.add_argument("--part")
    ap.add_argument("--machine", default="local")
    ap.add_argument("--cost-usd", type=float)
    ap.add_argument("--commit")
    ap.add_argument("--data", action="append", default=[])
    args = ap.parse_args(argv[:cut])

    case = Path(args.case).resolve()
    for rel, hint in FROZEN.items():
        if not (case / rel).is_file():
            print(f"run_record: {case / rel} is missing; {hint}", file=sys.stderr)
            return 2
    head = git(case, "rev-parse", "HEAD")
    has_git = head is not None
    for rel in FROZEN:
        if has_git and git(case, "status", "--porcelain", "--", rel).strip():
            print(f"run_record: {rel} has uncommitted changes; commit it before running", file=sys.stderr)
            return 2
    if not has_git and not args.commit:
        print("run_record: no git repository here; pass --commit <sha>", file=sys.stderr)
        return 2
    dirty = None
    if has_git:
        dirty = bool(git(case, "status", "--porcelain", "--", ".", ":(exclude)results", ":(exclude)data").strip())

    data_files = [Path(p).resolve() for p in args.data]
    if not data_files and (case / "data").is_dir():
        data_files = sorted(p for p in (case / "data").iterdir() if p.is_file())
    data = {}
    for p in data_files:
        try:
            key = p.relative_to(case).as_posix()
        except ValueError:
            key = p.as_posix()
        data[key] = sha256(p)

    t0 = time.time()
    choices_sha = sha256(case / "choices.md")
    review_sha = sha256(case / REVIEW)
    try:
        code = subprocess.run(command).returncode
    except OSError as e:
        print(f"run_record: cannot start {command[0]}: {e}", file=sys.stderr)
        code = 127
    t1 = time.time()

    start = datetime.fromtimestamp(t0, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record = {
        "run_id": f"{start}-{args.part or 'run'}",
        "part": args.part,
        "command": command,
        "started": iso(t0),
        "finished": iso(t1),
        "wall_s": round(t1 - t0, 3),
        "exit_code": code,
        "commit": args.commit or head.strip(),
        "commit_source": "arg" if args.commit else "git",
        "dirty": dirty,
        "choices_sha256": choices_sha,
        "review_sha256": review_sha,
        "data": data,
        "host": {
            "platform": platform.platform(),
            "cpu": platform.processor() or None,
            "logical_cpus": os.cpu_count(),
            "threads": os.environ.get("OMP_NUM_THREADS"),
            "machine": args.machine,
        },
        "cost_usd": args.cost_usd,
        "plugin_version": plugin_version(),
    }
    out = case / "results" / "runs.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
