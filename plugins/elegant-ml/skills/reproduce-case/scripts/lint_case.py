"""Lint case folders of the Elegant-ML repository.

Usage:
    python lint_case.py cases/<slug> [cases/<slug> ...]

Prints `ERROR <case>:<line>: <message>` and `WARN <case>:<line>: <message>`, then one summary line per case.
Exit code 1 when any ERROR. Legacy cases (front matter plugin_version absent or below 0.3.0) skip the choices.md
and runs.jsonl checks with one WARN.

ERROR: missing front matter key; slug differs from the folder; bad status or score; the `## At a glance` card
(labels, order, Verdict and Score agree with the front matter); non-legacy: a `results/<path>` in the README that
does not exist (WARN on legacy cases; paths inside an http(s) link or preceded by `/` are skipped), choices.md
missing, no successful clean run in runs.jsonl once status is beyond planned (clean = dirty false, or dirty null
with commit_source "arg", the commit given by --commit on a machine without git), a run whose choices_sha256
differs from the current choices.md.
Cases built under 0.3.1 or later (plugin_version >= 0.3.1) also get ERROR: reviews/choices-review.md missing once a
run is recorded or status is beyond planned; a run whose review_sha256 is absent or differs from the current review
file; status beyond planned without reviews/judge.md (the independent verified pass, saved verbatim).
WARN: status beyond planned with score_verified n/a; an interval `x [lo, hi]` that excludes x or has lo > hi
(a `%`, one unit word or a table `|` may sit between x and the bracket; in a table row only the first
`x | [lo, hi]` pair is checked, because a later numeric cell can be a bias column); a number in the `## At a glance` card that
matches no number of results/**/*.{json,csv,txt,md}.

Number tracing (warning 9, card only): a decimal counts when its literal has at least 3 digits after dropping a leading "0"
integer part (0.037, 12.5, 1.50; not 0.37, 1.5). It is traced when some results number, rounded or truncated to the
README number's decimal places, equals it in absolute value: directly, times 100 (percentages), or times 1e-6 on
lines that write amounts in millions (`6.19 M`). Skipped: lines that cite a published value (they contain published,
source, paper, reported, claim, original, arXiv or doi:), version strings (0.3.0), mantissas of `x \\times 10^n`,
numbers inside longer tokens, and everything when results/ holds no text file.
"""
import glob
import hashlib
import json
import re
import sys
from math import floor
from pathlib import Path

REQUIRED = ["title", "slug", "status", "domain", "problem", "sources", "data", "score_claimed", "score_verified",
            "updated", "rubric"]
STATUSES = {"planned", "reproduced", "partly-reproduced", "not-reproduced"}
SCORE = re.compile(r"^\d+/\d+$|^n/a$")
LABELS = ["Verdict", "Score", "Deciding choice", "Regime", "Main failure", "Checks"]
NUM = r"[-+\u2212]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
STOP = "of|in|on|at|to|for|and|or|by|with|is|are|from|the|within|below|above|under|over|outside|inside"
INTERVAL = re.compile(rf"(?<![\w.])({NUM})(?:\s*(?:%|(?!(?:{STOP})\b)[A-Za-z]+|\|))?\s*\[\s*({NUM})\s*[,;]\s*({NUM})\s*\]")
DECIMAL = re.compile(r"(?<![\w.])(?<!\d,)[-+\u2212]?(\d*\.(\d+))(?![\w])(?!\.\d)(?!\s*(?:\\times|\u00d7)\s*10)")
RESULT_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\w)")
RESULT_REF = re.compile(r"(?<![\w/.-])results/[\w.*/<>{}#-]*[\w*>}]")
MILLIONS = re.compile(r"\d\s*M\b|million")
PUBLISHED = re.compile(r"published|\bsource|\bpaper|reported|\bclaim|\boriginal|arXiv|doi:", re.I)


def fnum(s: str) -> float:
    return float(s.replace("\u2212", "-"))


def strip_value(v: str) -> str:
    v = v.strip()
    if v and v[0] in "\"'":
        end = v.find(v[0], 1)
        return v[1:end] if end > 0 else v[1:]
    return re.split(r"\s#", v, maxsplit=1)[0].strip()


def front_matter(lines: list[str]) -> tuple[dict[str, str], int]:
    """Top-level `key: value` pairs and the index of the first body line."""
    if not lines or lines[0].strip() != "---":
        return {}, 0
    fm = {}
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            return fm, i + 1
        m = re.match(r"([A-Za-z_][\w-]*):(.*)$", lines[i])
        if m:
            fm[m.group(1)] = strip_value(m.group(2))
    return fm, len(lines)


def version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v))


def sections(lines: list[str], start: int, pick) -> list[tuple[int, str]]:
    """(index, line) of every line inside H2 sections whose heading satisfies pick, heading included."""
    out, inside = [], False
    for i in range(start, len(lines)):
        if lines[i].startswith("## "):
            inside = pick(lines[i])
        if inside:
            out.append((i, lines[i]))
    return out


class Report:
    def __init__(self, name: str):
        self.name, self.errors, self.warns = name, 0, 0

    def error(self, line: int, msg: str):
        self.errors += 1
        print(f"ERROR {self.name}:{line}: {msg}")

    def warn(self, line: int, msg: str):
        self.warns += 1
        print(f"WARN {self.name}:{line}: {msg}")


def check_card(rep: Report, fm: dict, lines: list[str], start: int):
    card = sections(lines, start, lambda h: h.rstrip() == "## At a glance")
    if not card:
        rep.error(1, "section `## At a glance` is missing")
        return
    first = card[0][0] + 1
    bullets = {}
    order = []
    for i, line in card:
        m = re.match(r"- \*\*(.+?)\*\*:\s*(.*)$", line)
        if m:
            order.append(m.group(1))
            bullets.setdefault(m.group(1), (i + 1, m.group(2)))
    for lab in LABELS:
        if lab not in bullets:
            rep.error(first, f"card label **{lab}** is missing")
    present = [x for x in order if x in LABELS]
    if all(lab in bullets for lab in LABELS) and present != LABELS:
        rep.error(first, "card labels are out of order (expected " + ", ".join(LABELS) + ")")
    if "Verdict" in bullets:
        ln, text = bullets["Verdict"]
        m = re.match(r"([a-z-]+)", text)
        if "status" in fm and (not m or m.group(1) != fm["status"]):
            rep.error(ln, f"Verdict status {m.group(1) if m else text!r} differs from front matter status {fm['status']!r}")
    if "Score" in bullets:
        ln, text = bullets["Score"]
        get = lambda k: (re.search(rf"\b{k}\s+([^\s;,]+)", text) or [None, None])[1]
        ver, cla, rub = get("verified"), get("claimed"), get("rubric")
        if "score_verified" in fm and ver != fm["score_verified"]:
            rep.error(ln, f"Score verified {ver!r} differs from front matter score_verified {fm['score_verified']!r}")
        if "rubric" in fm and rub != fm["rubric"]:
            rep.error(ln, f"Score rubric {rub!r} differs from front matter rubric {fm['rubric']!r}")
        sv, sc = fm.get("score_verified", ""), fm.get("score_claimed", "")
        if cla is not None and "score_claimed" in fm and cla != sc:
            rep.error(ln, f"Score claimed {cla!r} differs from front matter score_claimed {sc!r}")
        if cla is None and re.match(r"\d+/\d+$", sv) and re.match(r"\d+/\d+$", sc) \
                and abs(int(sv.split("/")[0]) - int(sc.split("/")[0])) >= 2:
            rep.error(ln, "Score needs `claimed <y/14>` because verified and claimed differ by 2 or more")


def check_results_refs(rep: Report, case: Path, lines: list[str], start: int, legacy: bool):
    seen = set()
    report = rep.warn if legacy else rep.error
    for i in range(start, len(lines)):
        urls = [u.span() for u in re.finditer(r"https?://\S+", lines[i])]
        for m in RESULT_REF.finditer(lines[i]):
            ref = m.group(0)
            if ref in seen or re.search(r"[<>{}]", ref) or ref == "results/" or any(a <= m.start() < b for a, b in urls):
                continue
            seen.add(ref)
            if "*" in ref:
                found = glob.glob(str(case / ref), recursive=True)
            else:
                found = (case / ref).exists()
            if not found:
                report(i + 1, f"{ref} is named in the README and missing from the case folder")


def read_runs(rep: Report, path: Path) -> list[dict]:
    recs = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                recs.append(json.loads(line))
            except ValueError:
                rep.error(1, f"results/runs.jsonl line {n} is not valid JSON")
    return recs


def check_runs(rep: Report, case: Path, fm: dict, reviewed: bool):
    choices = case / "choices.md"
    if not choices.is_file():
        rep.error(1, "choices.md is missing")
    runs = case / "results" / "runs.jsonl"
    recs = read_runs(rep, runs) if runs.is_file() else []
    if fm.get("status") in STATUSES - {"planned"} and not any(
            r.get("exit_code") == 0 and (r.get("dirty") is False or (r.get("dirty") is None and r.get("commit_source") == "arg"))
            for r in recs):
        rep.error(1, "status is beyond planned and results/runs.jsonl holds no record with exit_code 0 and dirty false "
                     "(or dirty null with commit_source arg)")
    if choices.is_file():
        cur = hashlib.sha256(choices.read_bytes()).hexdigest()
        for r in recs:
            if r.get("choices_sha256") != cur:
                rep.error(1, f"run {r.get('run_id')}: choices.md changed after that run")
    if not reviewed:
        return
    beyond = fm.get("status") in STATUSES - {"planned"}
    review = case / "reviews" / "choices-review.md"
    if review.is_file():
        cur = hashlib.sha256(review.read_bytes()).hexdigest()
        for r in recs:
            if not r.get("review_sha256"):
                rep.error(1, f"run {r.get('run_id')}: no choices review on record before that run")
            elif r["review_sha256"] != cur:
                rep.error(1, f"run {r.get('run_id')}: reviews/choices-review.md changed after that run")
    elif recs or beyond:
        rep.error(1, "reviews/choices-review.md is missing: the independent choices review comes before the first run")
    if beyond and not (case / "reviews" / "judge.md").is_file():
        rep.error(1, "status is beyond planned and reviews/judge.md is missing: save the independent verified pass there")


def check_intervals(rep: Report, lines: list[str], start: int):
    for i in range(start, len(lines)):
        piped = False
        for m in INTERVAL.finditer(lines[i]):
            if "|" in m.group(0):  # shortcut: only the first `point | [interval]` per row; later cells may be a bias column
                if piped:
                    continue
                piped = True
            x, lo, hi = (fnum(g) for g in m.groups())
            if lo > hi:
                rep.warn(i + 1, f"interval has lo > hi: '{m.group(0)}'")
            elif not lo <= x <= hi:
                rep.warn(i + 1, f"interval excludes its point value: '{m.group(0)}'")


def results_numbers(case: Path) -> list[float] | None:
    files = [p for p in (case / "results").rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".csv", ".txt", ".md"}]
    if not files:
        return None
    vals = set()
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        vals.update(abs(float(t)) for t in RESULT_NUM.findall(text))
    return list(vals)


def check_tracing(rep: Report, case: Path, lines: list[str], start: int):
    nums = results_numbers(case)
    if nums is None:
        return
    rounded: dict[int, set[float]] = {}

    def traced(x: float, d: int, scale: float) -> bool:
        if (d, scale) not in rounded:
            rounded[d, scale] = {round(v * scale, d) for v in nums} | {floor(v * scale * 10**d + 1e-9) / 10**d for v in nums}
        return x in rounded[d, scale]

    for i, line in sections(lines, start, lambda h: h.rstrip() == "## At a glance"):
        if PUBLISHED.search(line):
            continue
        done = set()
        scales = (1, 100, 1e-6) if MILLIONS.search(line) else (1, 100)
        for m in DECIMAL.finditer(line):
            lit, frac = m.group(1), m.group(2)
            if len(lit.replace(".", "")) - lit.startswith("0.") < 3 or lit in done:
                continue
            done.add(lit)
            if not any(traced(abs(float(lit)), len(frac), k) for k in scales):
                rep.warn(i + 1, f"number {lit} matches no number in results/")


def lint(case_arg: str) -> Report:
    case = Path(case_arg).resolve()
    rep = Report(case.name)
    readme = case / "README.md"
    if not readme.is_file():
        rep.error(1, "README.md is missing")
        return rep
    lines = readme.read_text(encoding="utf-8").splitlines()
    fm, start = front_matter(lines)
    for key in REQUIRED:
        if key not in fm:
            rep.error(1, f"front matter key `{key}` is missing")
    if "slug" in fm and fm["slug"] != case.name:
        rep.error(1, f"slug {fm['slug']!r} differs from the folder name {case.name!r}")
    if "status" in fm and fm["status"] not in STATUSES:
        rep.error(1, f"status {fm['status']!r} is outside {sorted(STATUSES)}")
    for key in ("score_claimed", "score_verified"):
        if key in fm and not SCORE.match(fm[key]):
            rep.error(1, f"{key} {fm[key]!r} is neither <int>/<int> nor n/a")
    check_card(rep, fm, lines, start)
    version = version_tuple(fm.get("plugin_version", "0"))
    legacy = version < (0, 3, 0)
    check_results_refs(rep, case, lines, start, legacy)
    if legacy:
        rep.warn(1, "legacy case (plugin_version absent or below 0.3.0): choices.md and runs.jsonl checks are skipped")
    else:
        check_runs(rep, case, fm, reviewed=version >= (0, 3, 1))
    if fm.get("status") in STATUSES - {"planned"} and fm.get("score_verified") == "n/a":
        rep.warn(1, "status is beyond planned and score_verified is n/a (judge pass pending)")
    check_intervals(rep, lines, start)
    check_tracing(rep, case, lines, start)
    return rep


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    reports = [lint(a) for a in argv]
    for r in reports:
        print(f"{r.name}: {r.errors} errors, {r.warns} warnings")
    return 1 if any(r.errors for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
