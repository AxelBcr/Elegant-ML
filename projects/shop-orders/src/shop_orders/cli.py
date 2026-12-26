"""The commands: `uv run shop --help`."""

import argparse
import sqlite3
import sys
from datetime import date
from pathlib import Path

from . import data, evening, models


def main() -> None:
    parser = argparse.ArgumentParser(prog="shop", description="Every evening, the order for 50 products")
    parser.add_argument("--state", type=Path, default=Path("state"), help="folder of the shop (default: state)")
    add = parser.add_subparsers(dest="command", required=True).add_parser
    add("fetch", help="download the past sales and check them")
    add("evaluate", help="score the candidates; writes results/").add_argument(
        "--test", action="store_true", help="read the test rows, once, at the end")
    add("train", help="tune the rule on the logged sales; the gate decides")
    add("back", help="return to the previous version")
    add("evening", help="write the order list of today or DAY (YYYY-MM-DD); correct a past DAY").add_argument(
        "day", type=date.fromisoformat, nargs="?", default=date.today())
    add("forget", help="take a wrong DAY out of the log").add_argument("day", type=date.fromisoformat)
    add("replay", help="play the real evenings up to DAY in replay/, emptied first").add_argument(
        "day", type=date.fromisoformat)
    asked = parser.parse_args()
    try:
        if asked.command == "fetch":
            data.fetch()
        elif asked.command == "evaluate":
            from . import evaluate  # scikit-learn loads for this command alone
            evaluate.test() if asked.test else evaluate.validation()
        elif asked.command == "replay":
            evening.replay(data.DATA.parent / "replay", str(asked.day))
        elif asked.command == "forget":
            print(data.forget(asked.state, str(asked.day)))
        elif asked.command == "evening":
            problems, messages = evening.run(asked.state, str(asked.day))
            print(*problems, *messages, f"order list: {asked.state / 'orders' / str(asked.day)}.csv", sep="\n")
            if problems:
                sys.exit("PROBLEM: the list is a FALLBACK, one average day per product. Repair, then run again.")
        else:
            print({"train": models.train, "back": models.back}[asked.command](asked.state))
    except data.Refused as why:
        sys.exit(f"REFUSED {why}")
    except sqlite3.DatabaseError as why:
        sys.exit(f"REFUSED {asked.state / 'shop.db'} is damaged ({why}): put back its last copy")
    except OSError as why:
        sys.exit(f"REFUSED {why}: close the program that holds the file, or check the connection, then run again")
