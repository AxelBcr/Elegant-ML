"""Copy each finished run (write-up, code, small results) and every judge output into this folder.

Data, binary and large files stay out of the repository; each run lists them with size and sha256 in EXCLUDED.txt.
Usage: python publish.py [trial_root [out_folder]]   (out_folder is relative to this folder; default this folder)
"""
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "C:/Users/Axel/AppData/Local/Temp/elegant-ml-trial")
here = Path(__file__).parent / (sys.argv[2] if len(sys.argv) > 2 else "")
runs_out, res = here / "runs", here / "results"
skip_dirs = {".git", ".venv", "data", "data_raw", "raw", "__pycache__", ".pytest_cache"}
data_or_binary = re.compile(r"(?i)concrete_data|hour\.csv|day\.csv|winequality|\.(xls|xlsx|zip|npz|npy|parquet|pkl)$")
max_bytes = 100_000

shutil.rmtree(runs_out, ignore_errors=True)
shutil.rmtree(res / "judges", ignore_errors=True)
(res / "judges").mkdir(parents=True)
for run in sorted(p for p in (root / "runs").iterdir() if p.is_dir()):
    out, excluded = runs_out / run.name, []
    for f in sorted(run.rglob("*")):
        rel = f.relative_to(run)
        if f.is_dir() or skip_dirs & set(rel.parts):
            continue
        size = f.stat().st_size
        if size > max_bytes or data_or_binary.search(f.name):
            excluded.append(f"{rel.as_posix()}\t{size}\t{hashlib.sha256(f.read_bytes()).hexdigest()}")
            continue
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out / rel)
    log = subprocess.run(["git", "-C", str(run), "log", "--format=%h %ad %s", "--date=iso", "--name-status"],
                         capture_output=True, text=True).stdout
    (out / "COMMITS.txt").write_text(log, encoding="utf-8")
    (out / "EXCLUDED.txt").write_text("path\tbytes\tsha256\n" + "\n".join(excluded) + "\n", encoding="utf-8")
    shutil.copy2(root / "runs" / f"{run.name}.prompt.md", runs_out / f"{run.name}.prompt.md")
for line in (root / "judge_map.jsonl").read_text().splitlines():
    m = json.loads(line)
    shutil.copy2(root / "judge" / f"{m['judge']}.verdict.txt", res / "judges" / f"{m['run']}__{m['judge']}.md")
shutil.copy2(root / "ledger.jsonl", res / "ledger.jsonl")
shutil.copy2(root / "judge_map.jsonl", res / "judge_map.jsonl")
