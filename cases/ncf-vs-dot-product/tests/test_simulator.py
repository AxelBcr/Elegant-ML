import dataclasses

import numpy as np
import pytest
import torch

from conftest import circle_simulator
from ncf_vs_dot_product import ease, ials, mf, ncf
from ncf_vs_dot_product.evaluate import evaluate, evaluate_pairs


@pytest.fixture(scope="module")
def sim():
    return circle_simulator()


def _torch_arm(model, sp, epochs=5):
    torch.manual_seed(0)
    ncf.train(model, sp, sp.train_mask(), np.random.default_rng(0), epochs, "adam", 1e-3)
    return ncf.score_rows_fn(model, sp.n_items, users_per_call=64)


def test_every_arm_stays_below_the_oracle_and_simple_models_beat_popularity(sim):
    sp, logw = sim
    U, I = sp.n_users, sp.n_items
    hr = {}
    hr["oracle"] = evaluate(lambda us: logw[us], sp)["h"].mean()
    pop = np.bincount(sp.train[:, 1], minlength=I).astype(float)
    hr["ItemPop"] = evaluate(lambda us: np.broadcast_to(pop, (len(us), I)), sp)["h"].mean()
    hr["MF"] = evaluate(mf.train_mf(sp.train, U, I, 16, 64, np.random.default_rng(1))[0].score_rows, sp)["h"].mean()
    hr["iALS"] = evaluate(ials.train_ials(sp.train, U, I, 16, 8, np.random.default_rng(2))[0].score_rows, sp)["h"].mean()
    hr["EASE"] = evaluate(ease.EASE(sp.train, U, I, 50.0).score_rows, sp)["h"].mean()
    torch.manual_seed(0)
    hr["GMF"] = evaluate(_torch_arm(ncf.gmf(U, I, 8), sp), sp)["h"].mean()
    hr["MLP"] = evaluate(_torch_arm(ncf.mlp(U, I, (16, 16, 8)), sp), sp)["h"].mean()
    hr["NeuMF"] = evaluate(_torch_arm(ncf.neumf(U, I, 8, (16, 16, 8)), sp), sp)["h"].mean()
    bound = hr["oracle"] + 3 * np.sqrt(hr["oracle"] * (1 - hr["oracle"]) / U)
    assert all(v <= bound for k, v in hr.items()), hr
    assert all(hr[k] >= hr["ItemPop"] + 0.05 for k in ("MF", "iALS", "EASE")), hr


def test_no_look_ahead(sim):
    """Changing the test items and negatives leaves models trained with per-epoch test logging unchanged."""
    sp, _ = sim
    rng = np.random.default_rng(9)
    other = dataclasses.replace(sp, test=(sp.test + 1) % sp.n_items,
                                neg=rng.integers(0, sp.n_items, sp.neg.shape))
    mf_models, nets = [], []
    for s in (sp, other):
        log = lambda ep, m, s=s: evaluate(m.score_rows, s, full=False)  # noqa: E731
        mf_models.append(mf.train_mf(s.train, s.n_users, s.n_items, 8, 2, np.random.default_rng(3), log_every=1,
                                     on_log=log)[0])
        torch.manual_seed(4)
        net = ncf.gmf(s.n_users, s.n_items, 8)
        ncf.train(net, s, s.train_mask(), np.random.default_rng(4), 2, "adam", 1e-3,
                  on_epoch=lambda ep, m, loss, s=s: evaluate_pairs(lambda u, i: ncf.score_pairs(m, u, i), s))
        nets.append(net)
    assert np.array_equal(mf_models[0].P, mf_models[1].P) and np.array_equal(mf_models[0].bi, mf_models[1].bi)
    for a, b in zip(nets[0].state_dict().values(), nets[1].state_dict().values()):
        assert torch.equal(a, b)
