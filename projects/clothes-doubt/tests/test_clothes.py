import json

import numpy as np

from clothes_doubt.data import ROOT, split
from clothes_doubt.doubt import ask_person, doubt, fit_temperature, softmax, staircase, tuned_threshold
from clothes_doubt.train import gradients

rng = np.random.default_rng(0)


def invented(n, T):
    """Logits that are T times too large for labels drawn from their own probabilities."""
    z = rng.normal(0, 2, (n, 10))
    y = (softmax(z).cumsum(1) > rng.random((n, 1))).argmax(1)
    return T * z, y


def test_temperature_recovers_a_known_value():
    for known in (0.5, 1.0, 3.0):
        T, error = fit_temperature(*invented(20_000, known))
        assert abs(T - known) < 4 * error < 0.1 * known


def test_chow_rule_is_the_cheapest_on_calibrated_doubt():
    share_wrong = np.array([0.01, 0.04, 0.12, 0.3, 0.6])
    for c in (2, 5, 10, 50):
        every_choice = (np.arange(32)[:, None] >> np.arange(5)) & 1
        cheapest = np.where(every_choice, 1, c * share_wrong).sum(1).min()
        assert np.where(ask_person(share_wrong, c), 1, c * share_wrong).sum() == cheapest


def test_tuned_threshold_is_the_cheapest_and_the_staircase_finds_it_for_every_c():
    z, y = invented(300, 3.0)
    d, wrong = doubt(z), z.argmax(1) != y
    cost = lambda ask, c: np.where(ask, 1, c * wrong).sum()
    for c in (2, 5, 10, 50):
        best = min(cost(d > t, c) for t in [-1, *d])
        assert cost(d > tuned_threshold(d, wrong, c), c) == best
        assert np.isclose(cost(ask_person(staircase(d, wrong)(d), c), c), best)


def test_no_image_sits_in_two_parts():
    parts = split(seed=1)
    assert [len(rows) for rows in parts.values()] == [5_000, 10_000, 45_000]
    assert len(np.unique(np.concatenate(list(parts.values())))) == 60_000


def test_gradients_match_finite_differences():
    net = [(rng.normal(size=(6, 5)), rng.normal(size=5)), (rng.normal(size=(5, 3)), rng.normal(size=3))]
    x, y, h = rng.normal(size=(8, 6)), rng.integers(0, 3, 8), 1e-6
    for layer, grads in zip(net, gradients(net, x, y)[1]):
        for weight, g in zip(layer, grads):
            weight.flat[2] += h
            up = gradients(net, x, y)[0]
            weight.flat[2] -= 2 * h
            assert np.isclose((up - gradients(net, x, y)[0]) / (2 * h), g.flat[2], atol=1e-6)
            weight.flat[2] += h


def test_readme_shows_the_results_as_they_are():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    verdict = json.loads((ROOT / "results/verdict.json").read_text())
    assert (ROOT / "results/table.md").read_text() in readme
    assert f"**{verdict['verdict']}**" in readme
    assert f"Exact copies among the 70,000 images: {verdict['exact copies']}." in readme
