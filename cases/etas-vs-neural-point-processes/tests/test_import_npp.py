"""C3's AutoSTPP arm follows the plan's rule over the RunPod archives."""

from etas_vs_neural_point_processes import import_npp


def _run(root, config, code=0, scores=True):
    d = root / config
    d.mkdir(parents=True)
    (d / "status").write_text(f"exit={code} seconds=1 mode=train\n")
    if scores:
        (d / "augmented_catalog.csv").write_text("time,LL,TLL,SLL\n")
    return d


def test_autostpp_arm_follows_the_plan_rule(tmp_path, monkeypatch):
    out, d, e1, c = tmp_path / "out", tmp_path / "D" / "out", tmp_path / "out_E1", tmp_path / "out_C"
    monkeypatch.setattr(import_npp, "NPP_OUT", out)
    monkeypatch.setattr(import_npp, "RETRAINED", (d, e1, tmp_path / "out_E2"))
    monkeypatch.setattr(import_npp, "LR_ROOTS", (e1, c, out))
    src = "SanJac_10_autoint_stpp_seed_{}"
    for s in (1553, 1554, 1555):
        _run(out, src.format(s))  # batch A's test-only passes of the committed checkpoints share these names
    _run(d, src.format(1553), code=124, scores=False)
    d1554 = _run(d, src.format(1554))
    e1553, e1555 = _run(e1, src.format(1553)), _run(e1, src.format(1555))
    lr1553 = _run(e1, "SanJac_10_lr0p001_autoint_stpp_seed_1553")
    c1554, c1555 = (_run(c, f"SanJac_10_lr0p001_autoint_stpp_seed_{s}") for s in (1554, 1555))

    rule, arm = import_npp.autostpp_arm(False, {"winner": "0p004"})
    assert arm == {1553: e1553, 1554: d1554, 1555: e1555}, rule
    rule, arm = import_npp.autostpp_arm(True, {"winner": "0p004"})
    assert arm == {s: out / src.format(s) for s in (1553, 1554, 1555)}, rule
    rule, arm = import_npp.autostpp_arm(False, None)
    assert "incomplete" in rule and arm[1553] == e1553
    _, arm = import_npp.autostpp_arm(False, {"winner": "0p001"})
    assert arm == {1553: lr1553, 1554: c1554, 1555: c1555}
    _, arm = import_npp.autostpp_arm(True, {"winner": "0p01"})
    assert arm == {1553: None, 1554: None, 1555: None}
