import numpy as np

from conftest import needs_data
from ncf_vs_dot_product import data as D


@needs_data
def test_split_agrees_with_the_grouplens_zip():
    raw = D.parse_raw()
    ncf = np.r_[raw["train"], raw["test"]]
    zipped = D.load_ratings_dat()
    assert len(ncf) == len(zipped) == 1_000_209
    key = lambda u, r, t: np.lexsort((r, t, u))  # noqa: E731
    a = ncf[:, [0, 2, 3]][key(ncf[:, 0], ncf[:, 2], ncf[:, 3])]
    b = np.c_[zipped[:, 0] - 1, zipped[:, 2], zipped[:, 3]][key(zipped[:, 0] - 1, zipped[:, 2], zipped[:, 3])]
    assert np.array_equal(a, b), "user id = raw id - 1 with equal (rating, timestamp) multisets"
    last_train = np.full(D.N_USERS, -1)
    np.maximum.at(last_train, raw["train"][:, 0], raw["train"][:, 3])
    assert (raw["test"][:, 3] >= last_train[raw["test"][:, 0]]).all()


@needs_data
def test_holdout_rule(split):
    hold = D.build_holdout(split, log=lambda *a: None, write=False)
    users = split.train[:, 0]
    first = np.r_[True, users[1:] != users[:-1]]
    assert np.array_equal(hold.test, split.train[first, 1])
    assert len(hold.train) == len(split.train) - D.N_USERS == 988_129
    mask = split.train_mask()
    assert not mask[np.arange(D.N_USERS)[:, None], hold.neg].any()
    assert all(len(np.unique(r)) == 99 for r in hold.neg)
