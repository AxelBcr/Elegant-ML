"""Reads the test images once, prices every arm, writes results/."""

import csv
import json

import numpy as np

from .data import CLASSES, ROOT, first_copies, load, png, scale, split
from .doubt import ask_person, doubt, fit_temperature, softmax, staircase, tuned_threshold
from .train import SEEDS, forward

COSTS = np.array([2, 3, 5, 10, 20, 30, 50, 100])  # of one wrong label
ARMS = ["temperature", "raw", "tuned", "tuned at 10", "isotonic", "never ask", "always ask"]
CALIBRATION = [100, 300, 1000, 3000, 10000]
MARGIN, DRAWS, SAMPLE_SEED = 10, 2000, 0


def price(ask, wrong, c):
    """Cost of each photo, times 1,000: its mean is the cost per 1,000 photos."""
    return 1000 * np.where(ask, 1, c * wrong)


def asks(cal_z, cal_y, z):
    """Which photos each arm sends to a person, one row per cost c; and the thresholds of the tuned arm."""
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
    """Ten bins of confidence: photos, mean confidence, share correct."""
    p = softmax(z / T)
    sure, right = p.max(1), p.argmax(1) == y
    bins = np.minimum((sure * 10).astype(int), 9)
    return [
        (b / 10, (b + 1) / 10, int((bins == b).sum()), sure[bins == b].mean(), right[bins == b].mean())
        for b in np.unique(bins)
    ]


def with_means(a):
    """Adds the mean over the costs (third axis), then over the seeds (first axis)."""
    a = np.concatenate([a, a.mean(2, keepdims=True)], 2)
    return np.concatenate([a, a.mean(0, keepdims=True)], 0)


def table(name, header, rows):
    with (ROOT / "results" / name).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows([[f"{x:.6g}" if isinstance(x, float) else x for x in row] for row in rows])


def save(name, content):
    (ROOT / "results" / name).write_text(json.dumps(content) + "\n", newline="\n")


def pictures(test, truth, z, T):
    """2,000 random test photos as logits; 40 of them and the 40 most confident errors as images."""
    rows = np.random.default_rng(SAMPLE_SEED).choice(len(z), 2000, replace=False)
    said, p, scaled = z.argmax(1), softmax(z), softmax(z / T)
    short = lambda i: [round(float(x), 2) for x in z[i]]
    save("logits_seed0.json", {
        "sample_seed": SAMPLE_SEED, "T": T, "classes": CLASSES, "photo": rows.tolist(),
        "truth": truth[rows].tolist(), "said": said[rows].tolist(), "logits": [short(i) for i in rows],
    })
    wrong = np.flatnonzero(said != truth)
    show = lambda ids: [
        {"id": f"test-{i}", "image": png(test[i]), "truth": CLASSES[truth[i]], "said": CLASSES[said[i]],
         "sure": round(float(p[i].max()), 4), "sure_scaled": round(float(scaled[i].max()), 4), "logits": short(i)}
        for i in ids
    ]
    save("images_seed0.json", {
        "sample_seed": SAMPLE_SEED, "T": T, "classes": CLASSES,
        "sample_rule": "the first 40 of the 2,000 random photos of logits_seed0.json", "sample": show(rows[:40]),
        "errors_rule": "the 40 wrong labels with the highest raw confidence",
        "errors": show(wrong[np.argsort(doubt(z)[wrong])][:40]),
    })


def evaluate():
    images, labels = load("train")
    test, truth = load("t10k")
    costs, asked, few, stale, bins, temperatures = [], [], [], [], [], []
    for seed in SEEDS:
        weights = list(np.load(ROOT / f"out/net{seed}.npz").values())
        net = list(zip(weights[::2], weights[1::2]))
        cal = split(images, seed)["calibration"]
        cal_z, cal_y = forward(net, scale(images[cal]))[1].astype(float), labels[cal]
        z = forward(net, scale(test))[1].astype(float)
        wrong = z.argmax(1) != truth
        thresholds, sent = asks(cal_z, cal_y, z)
        asked.append(sent)
        costs.append([price(ask, wrong, COSTS[:, None]) for ask in sent])
        few.append([[price(ask, wrong, COSTS[:, None]).mean() for ask in asks(cal_z[:n], cal_y[:n], z)[1]]
                    for n in CALIBRATION])
        stale += [(seed, int(a), t, int(b), price(doubt(z) > t, wrong, b).mean())
                  for a, t in zip(COSTS, thresholds) for b in COSTS]
        T, error = fit_temperature(cal_z, cal_y)
        gaps = []
        for when, heat in (("before", 1.0), ("after", T)):
            found = reliability(z, truth, heat)
            bins += [(seed, when, *row) for row in found]
            gaps += [sum(n * abs(sure - right) for _, _, n, sure, right in found) / len(z),
                     -np.log(softmax(z / heat)[np.arange(len(z)), truth]).mean()]
        temperatures.append((seed, T, error, wrong.mean(), gaps[0], gaps[2], gaps[1], gaps[3]))
        if seed == 0:
            pictures(test, truth, z, T)

    costs = np.array(costs, np.float32)  # seed, arm, c, photo
    n = costs.shape[-1]
    draws = np.random.default_rng(SAMPLE_SEED).multinomial(n, np.full(n, 1 / n), DRAWS).astype(np.float32) / n
    mean, drawn = with_means(costs.mean(-1, dtype=float)), with_means(costs @ draws.T)
    asked = with_means(1000 * np.mean(asked, -1))
    against, against_drawn = mean - mean[:, [2]], drawn - drawn[:, [2]]
    ends = lambda a: np.percentile(a, [5, 95], axis=-1)
    (low, high), (d_low, d_high) = ends(drawn), ends(against_drawn)
    seeds, grid = [*SEEDS, "mean"], [*COSTS.tolist(), "mean"]
    table("costs.csv", "seed arm c cost low high minus_tuned minus_tuned_low minus_tuned_high asked_per_1000", [
        (s, arm, c, *(x[i, j, k] for x in (mean, low, high, against, d_low, d_high, asked)))
        for i, s in enumerate(seeds) for j, arm in enumerate(ARMS) for k, c in enumerate(grid)])
    table("stale.csv", "seed tuned_for threshold used_at cost", stale)
    table("reliability.csv", "seed when low high photos confidence correct", bins)
    table("temperatures.csv", "seed T standard_error test_error gap_before gap_after loss_before loss_after", temperatures)
    few = np.concatenate([few, [np.mean(few, 0)]])
    table("few_calibration.csv", "seed images arm cost", [
        (s, size, ARMS[j], few[i, k, j]) for i, s in enumerate(seeds) for k, size in enumerate(CALIBRATION) for j in (0, 2, 4)])

    def compare(a, b):
        a, b = ARMS.index(a), ARMS.index(b)
        lower, upper = ends(drawn[-1, a, -1] - drawn[-1, b, -1])
        return {"difference": mean[-1, a, -1] - mean[-1, b, -1], "low": lower, "high": upper}

    decides = compare("temperature", "tuned")
    save("verdict.json", {
        "verdict": "win" if decides["high"] < -MARGIN else "loss" if decides["low"] > MARGIN
        else "tie" if -MARGIN < decides["low"] and decides["high"] < MARGIN else "undecided",
        "temperature minus tuned": decides,
        "temperature minus raw": compare("temperature", "raw"),
        "tuned at 10 minus temperature": compare("tuned at 10", "temperature"),
        "isotonic minus tuned": compare("isotonic", "tuned"),
        "copies removed inside the 60,000": len(images) - len(first_copies(images)),
        "test images also in the 60,000": len({i.tobytes() for i in images} & {i.tobytes() for i in test}),
    })
    print("| Arm | Mean cost | Minus tuned |", *(f"c = {c} |" for c in COSTS))
    for j, arm in enumerate(ARMS):
        print(f"| {arm} | {mean[-1, j, -1]:.0f} ({low[-1, j, -1]:.0f} to {high[-1, j, -1]:.0f}) |",
              f"{against[-1, j, -1]:+.1f} ({d_low[-1, j, -1]:+.1f} to {d_high[-1, j, -1]:+.1f}) |",
              *(f"{x:.0f} |" for x in mean[-1, j, :-1]))
    print((ROOT / "results/verdict.json").read_text())
