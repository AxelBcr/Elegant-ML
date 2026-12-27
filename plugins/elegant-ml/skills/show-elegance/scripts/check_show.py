"""Checks a report folder (report.py, report.ipynb, play.src.html, play.html) against the rules of show-elegance.

    python check_show.py report
"""

import json
import re
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

import make_page

PARTS = {"rivals": r"against|rival", "the idea": r"\bidea\b", "each piece taken out": r"without",
         "where it breaks": r"falls? if|breaks?", "what it misses": r"miss"}
FILES = ("data.json", "report.py", "report.ipynb", "play.src.html", "play.html")
WORDS_PER_FIGURE = 45
LINES_PER_CELL = 3


class Page(HTMLParser):
    """The labels, controls and drawings of a page."""

    def __init__(self) -> None:
        super().__init__()
        self.targets, self.controls, self.drawings = set(), [], []

    def handle_starttag(self, tag: str, pairs: list) -> None:
        attributes = dict(pairs)
        if tag == "label":
            self.targets.add(attributes.get("for"))
        elif tag in ("input", "select", "textarea"):
            self.controls.append((attributes.get("id"), "aria-label" in attributes))
        elif tag in ("svg", "canvas"):
            self.drawings.append((attributes.get("id"), attributes.get("role") == "img" or attributes.get("aria-hidden") == "true"))


def notebook(folder: Path) -> list[str]:
    cells = json.loads((folder / "report.ipynb").read_text(encoding="utf-8"))["cells"]
    code = [cell for cell in cells if cell["cell_type"] == "code"]
    text = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown")
    outputs = [output for cell in code for output in cell["outputs"]]
    figures = [output for output in outputs if any(kind.startswith("image/") for kind in output.get("data", {}))]
    problems = []
    if [cell["execution_count"] for cell in code] != list(range(1, len(code) + 1)):
        problems.append("report.ipynb did not run from top to bottom in a fresh kernel: execute it again")
    if any(output["output_type"] == "error" for output in outputs):
        problems.append("report.ipynb holds an error")
    source = [part.split("\n", 1)[1].strip() for part in re.split(r"^# %%", (folder / "report.py").read_text(encoding="utf-8"),
                                                                 flags=re.M)[1:]]
    wanted = [re.sub(r"^# ?", "", part, flags=re.M).strip() if cell["cell_type"] == "markdown" else part
              for part, cell in zip(source, cells)]
    if len(source) != len(cells) or wanted != ["".join(cell["source"]).strip() for cell in cells]:
        problems.append("report.ipynb differs from report.py: convert and execute it again")
    silent = sum(not any(meta.get("alt") for meta in output["metadata"].values() if isinstance(meta, dict)) for output in figures)
    if silent:
        problems.append(f"{silent} of {len(figures)} figures have no text alternative (look.show(fig, alt))")
    long = max((len("".join(cell["source"]).strip().splitlines()) for cell in code), default=0)
    if long > LINES_PER_CELL:
        problems.append(f"a code cell has {long} lines, at most {LINES_PER_CELL}: move the drawing to figures.py")
    words = len(re.findall(r"[^\W\d_]{2,}", text))
    if words > WORDS_PER_FIGURE * len(figures):
        problems.append(f"{words} words for {len(figures)} figures, at most {WORDS_PER_FIGURE} per figure")
    headings = " ".join(re.findall(r"^#+ (.*)$", text, flags=re.M)).lower()
    problems += [f"no heading for {name}" for name, pattern in PARTS.items() if not re.search(pattern, headings)]
    return problems


def page(folder: Path) -> list[str]:
    built = (folder / "play.html").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as scratch:
        for name in ("play.src.html", "data.json"):
            (Path(scratch) / name).write_bytes((folder / name).read_bytes())
        fresh = make_page.build(Path(scratch) / "play.src.html").read_text(encoding="utf-8")
    problems = [] if built == fresh else ["play.html is stale: run make_page.py again"]
    if re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:)?//(?!www\.w3\.org)|url\(\s*["']?https?:|@import|\bfetch\(|XMLHttpRequest|\bimport\(""",
                 re.sub(r"<a\s[^>]*>", "", built)):
        problems.append("play.html asks another site or file for something: put it inside the page")
    if re.search(r"prefers-color-scheme:\s*dark|color-scheme:[\w\s]*\bdark", built):
        problems.append("play.html turns dark with the phone: keep one white ground")
    seen = Page()
    seen.feed(built)
    problems += [f'control {name} has no label: <label for="{name}">' for name, named in seen.controls if not named and name not in seen.targets]
    problems += [f'drawing {name} has no role="img" (or aria-hidden, for an icon)' for name, named in seen.drawings if not named]
    if not seen.controls:
        problems.append("play.html has no control: a page nobody can play with is a figure for the notebook")
    return problems


def main() -> int:
    folder = Path(sys.argv[1])
    problems = [f"{name} is missing" for name in FILES if not (folder / name).exists()] or notebook(folder) + page(folder)
    print("\n".join(problems) or f"{folder}: every rule holds. Now look at both files yourself.")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
