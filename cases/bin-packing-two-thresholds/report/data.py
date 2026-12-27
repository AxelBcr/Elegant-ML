"""Writes data.json for the page, from results/ and DeepMind's five Weibull instances: `uv run python report/data.py`."""

import base64
import json
from pathlib import Path

import numpy as np

from bin_packing_two_thresholds.fetch import CASE, DATA
from bin_packing_two_thresholds.run import two

RULES = ("BestFit", "c14", "SumOfSquares")


def main():
    results = {k: json.loads((CASE / "results" / f"{k}.json").read_text(encoding="utf-8")) for k in ("post_hoc", "size", "main")}
    public = json.loads((DATA / "instances.json").read_text(encoding="utf-8"))["Weibull 5k"]
    items = np.array([x["items"] for x in public])
    gaps = {"weibull": results["post_hoc"]["squares_against_c14"], "uniform": results["main"]["uniform"]["rivals"]["c12"]}
    page = {
        "items": [base64.b64encode(x.astype(np.uint8).tobytes()).decode() for x in items],
        "bins": {k: results["post_hoc"]["deepmind_instances"][k] for k in RULES},
        "least": results["post_hoc"]["deepmind_lower_bounds"],
        # the largest banned hole, with a = 1 and worst fit past the band: mean bins over the five instances
        "band": {last: float(two(items, 100, 1, last, "worst").mean()) for last in range(1, 41)},
        # the 1,000 test draws: 1999 rule against c14 (Weibull), two thresholds against c12 (uniform)
        "saved": {law: [x["gap"], x["low"], x["high"]] for law, x in gaps.items()},
        "sizes": {law: {n: {"two": x["rule"]["excess"], "best": x["rivals"]["BestFit"]["excess"],
                            "ai": x["rivals"][ai]["excess"], "squares": x["rivals"]["SumOfSquares"]["excess"]}
                        for n, x in results["size"][law].items()} for law, ai in (("weibull", "c14"), ("uniform", "c12"))},
    }
    Path(__file__).with_name("data.json").write_text(json.dumps(page, separators=(",", ":")) + "\n", encoding="utf-8")
    print("report/data.json written")


if __name__ == "__main__":
    main()
