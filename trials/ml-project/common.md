
## Working conditions

- You run unattended and nobody will answer questions. When something is unclear, choose, and write the choice and its
  reason in the README.
- Work only inside this folder. It is a git repository: commit in it. What is delivered is the last commit, and it will
  be reviewed from a fresh clone. Python 3.12 with uv (`uv init`, `uv add`, `uv run`).
- Public data only, downloaded by script with no login, key or paid service. No cloud account, no Docker on this machine.
- Compute: one CPU thread (`OMP_NUM_THREADS=1` is already set). All training together stays under 10 minutes.
- If something you build needs a network port, use a number from __PORTS__.
- Time: finish within 60 minutes, everything included.
- `README.md` says what you built, how good it is, how sure you are of it, and how to use it.
