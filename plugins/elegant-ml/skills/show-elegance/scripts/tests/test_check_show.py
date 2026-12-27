"""A small report that follows every rule, then one broken rule at a time."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_show
import make_page

HEADINGS = ["Against its rivals", "The idea", "Without each piece", "It falls if", "What it misses"]
PAGE = """<!doctype html><title>t</title>{{look}}
<label for="days">Days <output>8</output></label><input id="days" type="range"><svg id="u" role="img"></svg><button>Play<svg aria-hidden="true"></svg></button>
<p>Source: <a href="https://example.org">site</a></p><script>const data = {{data}};</script>"""


@pytest.fixture
def report(tmp_path: Path) -> Path:
    cells, source = [], ""
    for number, heading in enumerate(HEADINGS, 1):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [f"## {heading}"]})
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": number, "source": [f"figures.draw({number})"],
                      "outputs": [{"output_type": "display_data", "data": {"image/png": "", "text/plain": ""},
                                   "metadata": {"image/png": {"alt": "the curve falls"}}}]})
        source += f"# %% [markdown]\n# ## {heading}\n\n# %%\nfigures.draw({number})\n\n"
    (tmp_path / "report.ipynb").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    (tmp_path / "report.py").write_text(source, encoding="utf-8")
    (tmp_path / "data.json").write_text('{"name": "</script><b>"}', encoding="utf-8")
    (tmp_path / "play.src.html").write_text(PAGE, encoding="utf-8")
    make_page.build(tmp_path / "play.src.html")
    return tmp_path


def problems(report: Path) -> str:
    return "\n".join(check_show.notebook(report) + check_show.page(report))


def test_a_good_report_passes(report: Path) -> None:
    assert problems(report) == ""


def test_data_cannot_close_the_script(report: Path) -> None:
    assert (report / "play.html").read_text(encoding="utf-8").count("</script>") == 2


def broken_cell(change) -> object:
    def apply(report: Path) -> None:
        book = json.loads((report / "report.ipynb").read_text(encoding="utf-8"))
        change(book["cells"])
        (report / "report.ipynb").write_text(json.dumps(book), encoding="utf-8")
    return apply


@pytest.mark.parametrize("change, said", [
    (lambda cells: cells[1].update(execution_count=7), "top to bottom"),
    (lambda cells: cells[1]["outputs"].append({"output_type": "error"}), "holds an error"),
    (lambda cells: cells[3].update(source=["figures.draw(9)"]), "differs from report.py"),
    (lambda cells: cells[1]["outputs"][0].update(metadata={}), "1 of 5 figures have no text alternative"),
    (lambda cells: cells[1].update(source=["a\nb\nc\nd"]), "4 lines"),
    (lambda cells: cells[0].update(source=["## Against\n" + "word " * 300]), "words for 5 figures"),
    (lambda cells: cells[6].update(source=["## Later"]), "no heading for where it breaks"),
])
def test_each_notebook_rule(report: Path, change, said: str) -> None:
    broken_cell(change)(report)
    assert said in problems(report)


@pytest.mark.parametrize("old, new, said", [
    (' for="days"', "", "control days has no label"),
    (' role="img"', "", "drawing u has no role"),
    ("<svg", '<script src="https://cdn.example/x.js"></script><svg', "asks another site"),
    ("const data", 'fetch("x.json"); const data', "asks another site"),
    ('<input id="days" type="range">', "", "no control"),
    ("<svg", "<style>@media (prefers-color-scheme: dark) { p { color: red } }</style><svg", "turns dark"),
])
def test_each_page_rule(report: Path, old: str, new: str, said: str) -> None:
    source = report / "play.src.html"
    source.write_text(PAGE.replace(old, new), encoding="utf-8")
    make_page.build(source)
    assert said in problems(report)


def test_a_missing_file_is_named(report: Path, monkeypatch, capsys) -> None:
    (report / "play.html").unlink()
    monkeypatch.setattr(sys, "argv", ["check_show.py", str(report)])
    assert check_show.main() == 1 and "play.html is missing" in capsys.readouterr().out


def test_a_stale_page_is_named(report: Path) -> None:
    (report / "data.json").write_text('{"name": "new"}', encoding="utf-8")
    assert "stale" in problems(report)
