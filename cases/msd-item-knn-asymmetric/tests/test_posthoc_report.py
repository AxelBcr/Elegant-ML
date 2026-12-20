import numpy as np
import pytest

from msd_item_knn_asymmetric import posthoc


def fit_entry(f, seed, m):
    return {"factors": f, "seed": seed, "val_map": m, "e3": {"map500": m}}


def setup(monkeypatch, vectors):
    rng = np.random.default_rng(0)
    is_ap = rng.random(500) * 0.3
    vecs = {k: is_ap - 0.01 + 0.02 * rng.random(500) for k in vectors}
    monkeypatch.setattr(posthoc, "load_metrics", lambda: {"ease41k": {"val": {"1000": 0.10}}, "chosen": {"ease41k_lambda": 1000}})
    monkeypatch.setattr(posthoc, "is_star_e3", lambda m: is_ap)
    monkeypatch.setattr(posthoc, "save", lambda r: None)

    def load_ap(split, name):
        if name not in vecs:
            raise FileNotFoundError(name)
        return vecs[name]

    monkeypatch.setattr(posthoc, "load_ap", load_ap)


def test_report_keeps_earlier_comparison_when_vectors_are_missing(monkeypatch):
    setup(monkeypatch, ["posthoc_f4096_r9_a400_s2012"])
    kept = {"seeds": [2012], "e3_maps": [0.1], "e3_map_mean": 0.1, "val_maps": [0.1], "reading": "kept", "base_score": 2}
    r = {"fits": {"f2048_r9_a400_s2012": fit_entry(2048, 2012, 0.1), "f4096_r9_a400_s2012": fit_entry(4096, 2012, 0.12)},
         "compare": {"2048": kept}}
    posthoc.step_report(r)
    assert r["compare"]["2048"] == kept
    assert r["compare"]["4096"]["seeds"] == [2012] and r["compare"]["4096"]["IS_minus_iALS"]["n_users"] == 500
    assert r["pool_with_posthoc"]["best"] == "ials_4096"


def test_report_rejects_a_partial_seed_set(monkeypatch):
    setup(monkeypatch, ["posthoc_f2048_r9_a400_s2012"])
    r = {"fits": {"f2048_r9_a400_s2012": fit_entry(2048, 2012, 0.1), "f2048_r9_a400_s2013": fit_entry(2048, 2013, 0.1)}}
    with pytest.raises(FileNotFoundError):
        posthoc.step_report(r)
