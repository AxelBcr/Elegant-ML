"""The commands: `uv run shop --help`."""

import argparse
import sqlite3
import sys
from datetime import date
from pathlib import Path

from . import data, evening, models


def day(text: str) -> str:
    return date.fromisoformat(text).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser(prog="shop", description="Every evening, how much to order for each of 50 products")
    parser.add_argument("--state", type=Path, default=Path("state"), help="folder of the daily run (default: state)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download the past sales and check them")
    commands.add_parser("evaluate", help="score the candidates; writes results/").add_argument(
        "--test", action="store_true", help="read the test rows, once, at the end")
    commands.add_parser("train", help="tune the rule on the logged sales; the gate decides")
    commands.add_parser("back", help="return to the previous version")
    commands.add_parser("evening", help="write tonight's order list").add_argument(
        "day", type=day, nargs="?", default=date.today().isoformat(), help="YYYY-MM-DD (default: today)")
    commands.add_parser("replay", help="play real past evenings, deliveries simulated").add_argument(
        "last", type=day, help="last evening, YYYY-MM-DD, up to 2011-12-09")
    asked = parser.parse_args()
    try:
        if asked.command == "fetch":
            data.fetch()
        elif asked.command == "evaluate":
            from . import evaluate  # scikit-learn loads for this command alone
            evaluate.test() if asked.test else evaluate.validation()
        elif asked.command == "replay":
            evening.replay(asked.state, asked.last)
        elif asked.command == "evening":
            problems, alarms = evening.run(asked.state, asked.day)
            print(*problems, *alarms, f"order list: {asked.state / 'orders' / asked.day}.csv", sep="\n")
            if problems:
                sys.exit("PROBLEM: the list is a FALLBACK, one average day per product. Repair, then run again.")
        else:
            print({"train": models.train, "back": models.back}[asked.command](asked.state))
    except data.Refused as why:
        sys.exit(f"REFUSED {why}")
    except sqlite3.DatabaseError as why:
        sys.exit(f"REFUSED {asked.state / 'shop.db'} is damaged ({why}): put back its last copy")
