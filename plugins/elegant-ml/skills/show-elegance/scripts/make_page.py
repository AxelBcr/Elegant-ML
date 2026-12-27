"""Builds play.html, one file that opens by double click, from play.src.html and the data.json beside it.

    python make_page.py <folder>/play.src.html
"""

import json
import sys
from pathlib import Path

LOOK = Path(__file__).resolve().parents[1] / "assets" / "look.html"


def build(source: Path) -> Path:
    data = json.loads(source.with_name("data.json").read_text(encoding="utf-8"))
    text = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")  # keeps </script> out
    page = source.read_text(encoding="utf-8").replace("{{look}}", LOOK.read_text(encoding="utf-8"))
    page = page.replace("{{data}}", text)
    target = source.with_name(source.name.replace(".src", ""))
    target.write_text(page, encoding="utf-8", newline="\n")
    return target


if __name__ == "__main__":
    built = build(Path(sys.argv[1]))
    print(f"{built}: {built.stat().st_size / 1000:.0f} kB")
