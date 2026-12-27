"""Reads the test images once, prices every arm, writes results/."""

import csv
import json

import numpy as np

from .data import CLASSES, ROOT, load, png, scale, split
from .doubt import ask_person, doubt, fit_temperature, staircase, tuned_threshold
from .train import SEEDS, forward

COSTS = np.array([2, 3, 5, 10, 20, 30, 50, 100])  # of one wrong label
ARMS = ["temperature", "raw", "tuned", "tuned at 10", "isotonic", "never ask", "always ask"]
CALIBRATION = [100, 300, 1000, 3000, 10000]
EDGES = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 1]  # of confidence; finer near 1, where costly labels are decided
MARGIN, DRAWS, SAMPLE_SEED = 10, 2000, 0


def price(ask, wrong, c):
    """Cost of each photo, times 1,000: its mean is the cost per 1,000 photos."""
    return 1000 * np.where(ask, 1, c * wrong)


def asks(cal_z, cal_y, z):
    """The thresholds of the tuned arm, and the photos each arm sends to a person: one row per cost c."""
    c = COSTS[:, None]
    raw_cal, raw, wrong_cal = doubt(cal_z), doubt(z), cal_z.argmax(1) != cal_y
    thresholds = np.array([tuned_threshold(raw_cal, wrong_cal, cost) for cost in COSTS])
    nobody = np.zeros((len(COSTS), len(z)), bool)
    return thresholds, [
        ask_person(doubt(z, fit_temperature(cal_z, cal_y)[0]), c),
        ask_person(raw, c),
        raw > thresholds[:, None],
        nobody | (raw > thresholds[COSTS == 10]),
        ask_person(staircase(raw_cal, wrong_cal)(raw), c),
        nobody,
        ~nobody,
    ]


def reliability(z, y, T):
    """For each bin of confidence: its edges, photos, mean confidence, share correct."""
    sure, right = 1 - doubt(z, T), z.argmax(1) == y
    bins = np.digitize(sure, EDGES[1:-1])
    return [(EDGES[b], EDGES[b + 1], (bins == b).sum(), sure[bins == b].mean(), right[bins == b].mean())
            for b in np.unique(bins)]


def with_means(a):
    """Adds the mean over the costs (third axis), then over the seeds (first axis)."""
    a = np.concatenate([a, a.mean(2, keepdims=True)], 2)
    return np.concatenate([a, a.mean(0, keepdims=True)], 0)


def ends(draws):
    return np.percentile(draws, [5, 95], axis=-1)


def table(name, header, rows):
    with (ROOT / "results" / name).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows([[f"{x:.6g}" if isinstance(x, float) else x for x in row] for row in rows])


def save(name, content):
    (ROOT / "results" / name).write_text(json.dumps(content) + "\n", newline="\n")


def pictures(test, truth, z, T):
    """2,000 random test photos as logits; the first 40 of them and the 40 most confident errors as images."""
    raw, scaled, said = doubt(z), doubt(z, T), z.argmax(1)
    sample = np.random.default_rng(SAMPLE_SEED).choice(len(z), 2000, replace=False)
    wrong = np.flatnonzero(said != truth)
    logits = [[round(x, 2) for x in row] for row in z.tolist()]

    def show(rows):
        return [{"id": f"test-{i}", "image": png(test[i]), "truth": CLASSES[truth[i]], "said": CLASSES[said[i]],
                 "sure": round(1 - raw[i], 4), "sure_scaled": round(1 - scaled[i], 4), "logits": logits[i]} for i in rows]

    about = {"sample_seed": SAMPLE_SEED, "T": T, "classes": CLASSES}
    save("logits_seed0.json", {**about, "photo": sample.tolist(), "truth": truth[sample].tolist(),
                               "said": said[sample].tolist(), "logits": [logits[i] for i in sample]})
    save("images_seed0.json", {
        **about,
        "sample_rule": "the first 40 of the 2,000 random photos of logits_seed0.json", "sample": show(sample[:40]),
        "errors_rule": "the 40 wrong labels with the highest raw confidence",
        "errors": show(wrong[np.argsort(raw[wrong])][:40]),
    })


def evaluate():
    images, labels = load("train")
    test, truth = load("t10k")
    costs, asked, few, stale, bins, temperatures = [], [], [], [], [], []
    for seed in SEEDS:
        weights = list(np.load(ROOT / f"out/net{seed}.npz").values())
        net = list(zip(weights[::2], weights[1::2]))
        cal = split(seed)["calibration"]
        cal_z, cal_y = forward(net, scale(images[cal]))[1].astype(float), labels[cal]
        z = forward(net, scale(test))[1].astype(float)
        wrong = z.argmax(1) != truth
        for size in CALIBRATION:
            thresholds, sent = asks(cal_z[:size], cal_y[:size], z)
            prices = np.array([price(ask, wrong, COSTS[:, None]) for ask in sent])
            few += [(seed, size, ARMS[arm], prices[arm].mean()) for arm in (0, 2, 4)]
        # The last size is the whole calibration part: these are the results that count.
        costs.append(prices)
        asked.append(np.mean(sent, -1) * 1000)
        stale += [(seed, a, t, b, price(doubt(z) > t, wrong, b).mean()) for a, t in zip(COSTS, thresholds) for b in COSTS]
        T, error = fit_temperature(cal_z, cal_y)
        temperatures.append((seed, T, error, wrong.mean()))
        for when, heat in (("before", 1), ("after", T)):
            bins += [(seed, when, *row) for row in reliability(z, truth, heat)]
        if seed == 0:
            pictures(test, truth, z, T)

    costs = np.array(costs)  # seed, arm, c, photo
    n = costs.shape[-1]
    draws = np.random.default_rng(SAMPLE_SEED).multinomial(n, np.full(n, 1 / n), DRAWS) / n
    mean, drawn, asked = with_means(costs.mean(-1)), with_means(costs @ draws.T), with_means(np.array(asked))
    columns = [mean, *ends(drawn), mean - mean[:, [2]], *ends(drawn - drawn[:, [2]]), asked]
    table("costs.csv", "seed arm c cost low high minus_tuned minus_tuned_low minus_tuned_high asked_per_1000", [
        (seed, arm, c, *(column[i, j, k] for column in columns))
        for i, seed in enumerate([*SEEDS, "mean"]) for j, arm in enumerate(ARMS) for k, c in enumerate([*COSTS, "mean"])])
    table("stale.csv", "seed tuned_for threshold used_at cost", stale)
    table("few_calibration.csv", "seed images arm cost", few)
    table("reliability.csv", "seed when low high photos confidence correct", bins)
    table("temperatures.csv", "seed T standard_error test_error", temperatures)

    def compare(a, b):
        a, b = ARMS.index(a), ARMS.index(b)
        low, high = ends(drawn[-1, a, -1] - drawn[-1, b, -1])
        return {"difference": mean[-1, a, -1] - mean[-1, b, -1], "low": low, "high": high}

    decides = compare("temperature", "tuned")
    save("verdict.json", {
        "verdict": "win" if decides["high"] < -MARGIN else "loss" if decides["low"] > MARGIN
        else "tie" if -MARGIN < decides["low"] and decides["high"] < MARGIN else "undecided",
        "temperature minus tuned": decides,
        "temperature minus raw": compare("temperature", "raw"),
        "tuned at 10 minus temperature": compare("tuned at 10", "temperature"),
        "exact copies": len(images) + len(test) - len({image.tobytes() for part in (images, test) for image in part}),
    })
    lines = [["Arm", *(f"c = {c}" for c in COSTS), "Mean", "Mean minus tuned"], ["---"] * (len(COSTS) + 3)]
    for arm, prices, low, high, gap, gap_low, gap_high in zip(ARMS, *(column[-1] for column in columns[:-1])):
        lines.append([arm, *(f"{x:.0f}" for x in prices[:-1]), f"{prices[-1]:.0f} ({low[-1]:.0f} to {high[-1]:.0f})",
                      f"{gap[-1]:+.1f} ({gap_low[-1]:+.1f} to {gap_high[-1]:+.1f})"])
    shown = "".join("| " + " | ".join(line) + " |\n" for line in lines)
    (ROOT / "results/table.md").write_text(shown, newline="\n")
    print(shown + (ROOT / "results/verdict.json").read_text())
