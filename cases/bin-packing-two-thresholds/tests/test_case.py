import numpy as np
import pytest

from bin_packing_two_thresholds import draws, pack, rules

CAPACITY = 100
RULES = {
    "best_fit": rules.best_fit,
    "first_fit": rules.first_fit,
    "worst_fit": lambda i, r: rules.worst_fit(i, r, CAPACITY),
    "c12": rules.c12,
    "eoh": rules.eoh,
    "two_worst": lambda i, r: rules.two_thresholds(i, r, CAPACITY, 1, 21, "worst"),
    "two_first": lambda i, r: rules.two_thresholds(i, r, CAPACITY, 5, 24, "first"),
    "two_best": lambda i, r: rules.two_thresholds(i, r, CAPACITY, 0, 15, "best"),
}


def used_by_skeleton(items, priority):
    return int((pack.skeleton(items, CAPACITY, priority) != CAPACITY).sum())


@pytest.mark.parametrize("name", RULES)
def test_fast_loop_agrees_with_deepminds_loop(name):
    instances = draws.draw("weibull", 6, 400, split="development")
    fast = pack.scan(instances, CAPACITY, rules.table(RULES[name], CAPACITY))
    assert fast.tolist() == [used_by_skeleton(x, RULES[name]) for x in instances]


def test_c14_agrees_with_deepminds_loop():
    instances = draws.draw("weibull", 6, 400, split="development")
    own = rules.table(lambda i, r: rules.c14_own(i, r, CAPACITY), CAPACITY)
    fast = pack.scan(instances, CAPACITY, own, minus_previous=True)
    assert fast.tolist() == [used_by_skeleton(x, rules.c14) for x in instances]


def squares_by_hand(items, capacity, weight=None, penalty=0):
    """Sum-of-Squares by trying every bin and recounting the levels, the definition word for word."""
    weight = np.ones(capacity + 1) if weight is None else weight
    bins = []
    for item in items:
        options = []
        for k in range(len(bins) + 1):
            level = bins[k] if k < len(bins) else 0
            if level + item > capacity:
                continue
            after = [*bins[:k], level + item, *bins[k + 1:]]
            counts = np.bincount([b for b in after if b < capacity], minlength=capacity + 1).astype(int)
            options.append(((weight * (counts**2 + penalty * counts)).sum(), -level, k))
        k = min(options)[2]
        bins[k:k + 1] = [(bins[k] if k < len(bins) else 0) + item]
    return len(bins)


def test_sum_of_squares_agrees_with_its_definition():
    instances = draws.draw("weibull", 4, 120, split="development")
    assert pack.squares(instances, CAPACITY, np.ones(CAPACITY + 1)).tolist() == [squares_by_hand(x, CAPACITY) for x in instances]


def test_weighted_squares_agree_with_their_definition():
    weight = 2.0 ** -(np.arange(151) % 5)  # powers of two, so that sums are exact and ties are true ties
    dead = np.ones(151)
    dead[draws.dead_ends("uniform")] = 2.0**30
    instances = draws.draw("uniform", 4, 80, split="development")
    for w, penalty in ((weight, 4), (dead, 0)):
        assert pack.squares(instances, 150, w, float(penalty)).tolist() == [squares_by_hand(x, 150, w, penalty) for x in instances]


def test_levels_no_items_can_complete():
    assert draws.dead_ends("uniform") == list(range(131, 150))  # holes of 1 to 19, smallest item 20
    assert draws.dead_ends("weibull") == []


def test_share_of_items_matches_the_draws():
    for law in ("weibull", "uniform"):
        items = draws.draw(law, 200, 1000).ravel()
        share = draws.share_up_to(law)
        assert all(abs((items <= g).mean() - share[g]) < 0.01 for g in range(len(share)))


def test_two_thresholds_on_bins_worked_by_hand():
    # item 40, a 1, b 21: rooms 41 (keeps 1), 55 (keeps 15, banned), 70 (keeps 30), 100 (empty)
    def pick(rooms, then="worst"):
        return int(np.argmax(rules.two_thresholds(40, np.array(rooms), 100, 1, 21, then)))

    assert pick([70, 55, 41, 100]) == 2
    assert pick([55, 100]) == 1
    assert pick([55, 70, 90, 100]) == 2
    assert pick([55, 70, 90, 100], "first") == 1
    assert pick([90, 55, 70, 100], "best") == 2


def test_an_item_too_large_for_the_band():
    # item 85 leaves 15 even in an empty bin: the published function takes the first bin, the prose opens a new one
    rooms = np.array([90, 100])
    literal = lambda i, r: rules.two_thresholds(i, r, 100, 1, 21, "worst")
    assert int(np.argmax(literal(85, rooms))) == 0
    assert int(np.argmax(rules.open_new_when_all_banned(literal, 100)(85, rooms))) == 1


def test_no_rule_beats_the_lower_bound_and_every_item_is_packed():
    instances = draws.draw("weibull", 3, 300, split="development")
    for x in instances:
        bins = pack.skeleton(x, CAPACITY, RULES["two_worst"])
        assert (CAPACITY - bins).sum() == x.sum() and bins.min() >= 0
        assert (bins != CAPACITY).sum() >= np.ceil(x.sum() / CAPACITY)


def test_draws_are_whole_in_range_and_extend():
    w = draws.draw("weibull", 40)
    assert w.min() >= 1 and w.max() <= 100
    assert abs(w.mean() - 39.68) < 0.15  # truncated Weibull(3, 45)
    u = draws.draw("uniform", 200)
    assert (u.min(), u.max()) == (20, 100)
    assert (draws.draw("weibull", 2, 100) == w[:2, :100]).all()
