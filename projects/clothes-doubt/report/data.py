"""Everything the report and the page show, written to report/data.json. `uv run clothes` trains the networks first.

    uv run python report/data.py
"""

import csv
import json
from pathlib import Path

import numpy as np
from clothes_doubt import data, evaluate
from clothes_doubt.doubt import ask_person, doubt, fit_temperature
from clothes_doubt.train import SEEDS, forward

HERE = Path(__file__).parent
SEED, PHOTOS, PRICE = 0, 40, 10
COSTS = evaluate.COSTS[:, None]
OFF_CENTRE = range(4)  # pixels, of 28


def result(name: str) -> list[dict]:
    with (data.ROOT / "results" / name).open() as file:
        return list(csv.DictReader(file))


def moved(images: np.ndarray, pixels: int) -> np.ndarray:
    """The same photos, framed some pixels further to the right."""
    after = np.zeros((len(images), 28, 28), images.dtype)
    after[:, :, pixels:] = images.reshape(-1, 28, 28)[:, :, :28 - pixels]
    return after.reshape(-1, 784)


def against(costs: np.ndarray, ours: np.ndarray) -> dict:
    """Extra cost over ours on the test photos, with the interval of BAR.md: the same photos drawn again for both."""
    gap = np.mean(costs, axis=(0, 1)) - np.mean(ours, axis=(0, 1))
    n = len(gap)
    draws = np.random.default_rng(evaluate.SAMPLE_SEED).multinomial(n, np.full(n, 1 / n), evaluate.DRAWS) / n
    return {"extra": gap.mean(), "interval": np.percentile(draws @ gap, [5, 95]).tolist()}


def main() -> None:
    images, labels = data.load("train")
    test, truth = data.load("t10k")
    shake = np.random.default_rng(SEED)
    arms, shaken, off_centre = [], [], []
    for seed in SEEDS:
        weights = list(np.load(data.ROOT / f"out/net{seed}.npz").values())
        outputs = lambda photos: forward(list(zip(weights[::2], weights[1::2])), data.scale(photos))[1].astype(float)
        rows = data.split(seed)["calibration"]
        kept, y = outputs(images[rows]), labels[rows]
        z = outputs(test)
        wrong = z.argmax(1) != truth
        T = fit_temperature(kept, y)[0]
        arms.append([evaluate.price(ask, wrong, COSTS) for ask in evaluate.asks(kept, y, z)[1]])
        kept_shaken, z_shaken = (each * shake.normal(1, 0.05, each.shape) for each in (kept, z))
        ask = ask_person(doubt(z_shaken, fit_temperature(kept_shaken, y)[0]), COSTS)
        shaken.append(evaluate.price(ask, z_shaken.argmax(1) != truth, COSTS))
        for pixels in OFF_CENTRE:
            z = outputs(moved(images[rows], pixels))
            again = fit_temperature(z, y)[0]
            off_centre.append({"seed": seed, "pixels": pixels, "T again": again, "wrong": (z.argmax(1) != y).mean()} | {
                name: evaluate.price(ask_person(doubt(z, heat), PRICE), z.argmax(1) != y, PRICE).mean()
                for name, heat in (("kept", T), ("again", again))})
        if seed == 0:
            page = play(outputs, images[rows], y, T)

    arms = np.array(arms).swapaxes(0, 1)  # arm, seed, c, photo
    arm = dict(zip(evaluate.ARMS, arms))
    gap = lambda costs: against(costs, arm["temperature"])
    content = {
        **page,
        "test": {name: [float(row["cost"]) for row in result("costs.csv") if row["seed"] == "mean" and row["arm"] == name]
                 for name in evaluate.ARMS},
        "rivals": {"a threshold tuned for each price": gap(arm["tuned"]), "a staircase from doubt to errors": gap(arm["isotonic"])},
        "pieces": {"the number: doubt as the network gives it": gap(arm["raw"]),
                   "the price: threshold kept from 10": gap(arm["tuned at 10"]),
                   "placebo: outputs shaken by 5 %": gap(np.array(shaken))},
        "few": [[row["arm"], int(row["images"]), float(row["cost"])] for row in result("few_calibration.csv")],
        "sure": [[row["when"], float(row["confidence"]), float(row["correct"])] for row in result("reliability.csv")
                 if int(row["photos"]) >= 100],
        "by_price": [[int(row["c"]), *(float(row[key]) for key in ("minus_tuned", "minus_tuned_low", "minus_tuned_high"))]
                     for row in result("costs.csv") if (row["seed"], row["arm"]) == ("mean", "temperature") and row["c"] != "mean"],
        "off_centre": off_centre,
    }
    (HERE / "data.json").write_text(json.dumps(content, separators=(",", ":")), encoding="utf-8", newline="\n")
    print(content["rivals"], content["pieces"], *off_centre[:4], sep="\n")


def play(outputs, images: np.ndarray, y: np.ndarray, T: float) -> dict:
    """For the page: photos asked about and wrong labels left, at each T, price and framing; and 40 photos, all of them
    calibration photos of training 0, the ones that set T."""
    heats = sorted({*np.arange(1, 6.01, 0.1).round(1).tolist(), round(T, 2)} - {round(T, 1)})
    z = [outputs(moved(images, pixels)) for pixels in OFF_CENTRE]
    asked, left = [], []
    for each in z:
        doubts, wrong = np.array([doubt(each, heat) for heat in heats]), each.argmax(1) != y
        asked.append([ask_person(doubts, c).sum(1).tolist() for c in evaluate.COSTS])
        left.append([(~ask_person(doubts, c) & wrong).sum(1).tolist() for c in evaluate.COSTS])
    drawn = np.random.default_rng(SEED).choice(len(y), PHOTOS, replace=False)
    drawn = drawn[np.argsort(doubt(z[0][drawn], T))]
    return {
        "T": round(T, 2), "heats": heats, "prices": evaluate.COSTS.tolist(), "count": len(y), "asked": asked, "left": left,
        "classes": data.CLASSES,
        "photos": [{"image": data.png(images[i]), "truth": int(y[i]), "outputs": [each[i].round(2).tolist() for each in z]}
                   for i in drawn],
    }


if __name__ == "__main__":
    main()
