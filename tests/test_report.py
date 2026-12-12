import json

import numpy as np
import torch

from q8 import data, models, report, train


def test_report_topic1_shape(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)

    def fake(n):
        return rng.random((n, 784), dtype=np.float32), rng.integers(0, 10, n)

    monkeypatch.setattr(data, "splits", lambda: {"train": fake(200), "val": fake(50),
                                                 "test": fake(300)})

    def get(seed):
        torch.manual_seed(seed)
        return models.mlp(32).eval(), {"val": [1.0]}

    monkeypatch.setattr(train, "get", get)
    t1 = report.topic1(tmp_path, seeds=range(2), charts=False)
    saved = json.loads((tmp_path / "data" / "t1.json").read_text())
    assert saved == json.loads(json.dumps(t1))
    assert set(t1) >= {"settings", "epochs", "per_seed", "summary", "post", "env"}
    row = t1["per_seed"][0]
    assert set(row) == {"seed", "acc_f32", "acc_int8", "change_pts", "agree", "n_disagree",
                        "only_f32_right", "only_int8_right",
                        "state_bytes_f32", "state_bytes_int8", "raw_bytes_f32", "raw_bytes_int8"}
    assert 0 <= row["agree"] <= 1 and row["n_disagree"] == round((1 - row["agree"]) * 300)
    assert row["change_pts"] == (row["acc_int8"] - row["acc_f32"]) * 100
    assert row["only_f32_right"] + row["only_int8_right"] <= row["n_disagree"]
    assert set(t1["summary"]["agree"]) == {"mean", "min", "max"}
    assert t1["env"]["engine"] == "qnnpack"


def test_report_topic2_shape(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)

    def fake(n):
        return rng.random((n, 784), dtype=np.float32), rng.integers(0, 10, n)

    monkeypatch.setattr(data, "splits", lambda: {"train": fake(200), "val": fake(50),
                                                 "test": fake(120)})

    def get(seed):
        torch.manual_seed(seed)
        return models.mlp(32).eval(), {"val": [1.0]}

    monkeypatch.setattr(train, "get", get)
    t2 = report.topic2(tmp_path, seeds=range(2), charts=False)
    assert json.loads((tmp_path / "data" / "t2.json").read_text()) == json.loads(json.dumps(t2))
    row = t2["per_seed"][1]
    for scheme in ("tensor", "channel"):
        r = row[scheme]
        assert r["bit_equal"] is True
        for k in ("acc", "agree", "agree_b1"):
            assert 0 <= r[k] <= 1
        assert len(r["weight_rel_err"]) == 3 and len(r["zero_share"]) == 3
    for k in ("agree_weights_only", "agree_inputs_only", "batch_vs_single"):
        assert 0 <= row[k] <= 1
    assert set(t2["summary"]["tensor"]["agree"]) == {"mean", "min", "max"}


def test_report_topic3_merges(tmp_path):
    def fake(system, f32, int8, agree=0.99):
        t = lambda ms: {"median": ms, "min": ms, "p90": ms}  # noqa: E731
        return {"env": {"system": system, "cpu": "cpu"}, "skipped": {}, "rule": "r",
                "timing": {"torch_f32": {"1": t(f32 * 10), "1000": t(f32)},
                           "torch_ao_int8[x]": {"1": t(int8 * 10), "1000": t(int8)}},
                "quality": {"torch_f32": {"acc": 0.9, "agree": 1.0},
                            "torch_ao_int8[x]": {"acc": 0.89, "agree": agree}}}
    d = tmp_path / "data" / "t3"
    d.mkdir(parents=True)
    for r, (f, q) in enumerate([(2.0, 30.0), (2.2, 28.0), (1.8, 35.0)], 1):
        (d / f"mac_t1_r{r}.json").write_text(json.dumps(fake("Darwin", f, q, 0.99 + r / 1000)))
    (d / "linux_t1_r1.json").write_text(json.dumps(fake("Linux", 20.0, 5.0)))
    t3 = report.topic3(tmp_path, charts=False)
    assert t3["machines"] == ["mac", "linux"] and t3["groups"] == ["mac", "linux"]
    m = t3["timing"]["mac"]["torch_ao_int8[x]"]["1000"]
    assert m == {"median": 30.0, "run_min": 28.0, "run_max": 35.0, "runs": 3}
    assert t3["speedup"]["mac"]["torch_ao_int8[x]"]["1000"] == 2.0 / 30.0
    assert t3["speedup"]["linux"]["torch_ao_int8[x]"]["1"] == 4.0
    assert t3["quality"]["mac"]["torch_ao_int8[x]"]["agree_by_run"] == [0.991, 0.992, 0.993]
    assert json.loads((tmp_path / "data" / "t3.json").read_text()) == t3
    (d / "apple_r1.json").write_text(json.dumps(fake("Darwin", 2.5, 0.25)))
    t3 = report.topic3(tmp_path, charts=False)
    assert t3["speedup"]["apple"]["torch_ao_int8[x]"]["1000"] == 10.0
    assert "apple" not in t3["machines"]


def test_merge_runs_refuses_mixed_machines():
    import pytest
    t = {"median": 1.0, "min": 1.0, "p90": 1.0}
    run = lambda cpu, ks=("a",): {"env": {"cpu": cpu, "threads": 1}, "quality": {},  # noqa: E731
                                  "timing": {k: {"1": t} for k in ks}}
    with pytest.raises(ValueError, match="setup"):
        report.merge_runs([run("8573C"), run("6975P-C")])
    with pytest.raises(ValueError, match="variants"):
        report.merge_runs([run("x"), run("x", ("a", "b"))])


def test_topic3_needs_both_machines(tmp_path):
    import pytest
    (tmp_path / "data" / "t3").mkdir(parents=True)
    (tmp_path / "data" / "t3.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="linux"):
        report.topic3(tmp_path, charts=False)
    assert (tmp_path / "data" / "t3.json").read_text() == "{}"


def test_pick_pct_ties_to_less_clipping():
    assert report.pick_pct({100.0: 0.8, 99.9: 0.85, 99.0: 0.85, 95.0: 0.7}) == 99.9
    assert report.pick_pct({100.0: 0.8, 99.0: 0.8}) == 100.0


def _fake_world(monkeypatch, test_seed=0):
    rng = np.random.default_rng(0)

    def fake(n, r=rng):
        return r.random((n, 784), dtype=np.float32), r.integers(0, 10, n)

    tr, va = fake(100), fake(60)
    te = fake(80, np.random.default_rng(test_seed))
    monkeypatch.setattr(data, "splits", lambda: {"train": tr, "val": va, "test": te})

    def get(seed, epochs=None, width=1024):
        torch.manual_seed(seed + width)
        return models.mlp(32).eval(), {"val": [1.0]}

    monkeypatch.setattr(train, "get", get)


def test_report_topic4_shape(tmp_path, monkeypatch):
    _fake_world(monkeypatch)
    t4 = report.topic4(tmp_path, seeds=range(2), widths=(32, 1024), charts=False)
    saved = json.loads((tmp_path / "data" / "t4.json").read_text())
    assert saved == json.loads(json.dumps(t4))
    assert set(t4["clip"]) == {"8", "6", "4", "3", "2"}
    assert set(t4["clip"]["4"]["channel"]) == {"pct", "val_acc"}
    row = t4["widths"]["32"]["per_seed"][1]
    assert row["seed"] == 1 and 0 <= row["acc_f32"] <= 1
    cell = row["bits"]["8"]["tensor"]["max"]
    assert set(cell) == {"acc", "change_pts", "agree"}
    assert cell["change_pts"] == (cell["acc"] - row["acc_f32"]) * 100
    s = t4["widths"]["32"]["summary"]
    assert s["bits"]["8"]["tensor"]["max"]["agree"]["mean"] > \
        s["bits"]["2"]["tensor"]["max"]["agree"]["mean"]
    assert len(t4["outliers"]) == 3 and t4["outliers"][0]["max_over_p999"] >= 1
    assert set(t4["zero_share"]["2"]) == {"tensor", "channel"}


def test_clip_choice_uses_val_only(tmp_path, monkeypatch):
    _fake_world(monkeypatch, test_seed=0)
    a = report.topic4(tmp_path, seeds=range(1), widths=(32,), charts=False)["clip"]
    _fake_world(monkeypatch, test_seed=99)
    b = report.topic4(tmp_path, seeds=range(1), widths=(32,), charts=False)["clip"]
    assert a == b


def test_topic4_charts(tmp_path, monkeypatch):
    _fake_world(monkeypatch)
    report.topic4(tmp_path, seeds=range(2), widths=(32, 1024), charts=True)
    assert (tmp_path / "t4_bits.png").exists() and (tmp_path / "t4_widths.png").exists()


def test_rival_width_rule():
    from q8 import quant
    h = report.rival_width(1_874_431)
    assert h == 393
    assert quant.state_bytes(models.mlp(h)) <= 1_874_431 < quant.state_bytes(models.mlp(h + 1))


def test_raw_bytes_int4_per_row():
    w, b = report.wb_counts(393)
    assert (w, b) == (784 * 393 + 393 * 393 + 393 * 10, 393 + 393 + 10)
    assert report.curve_bytes(393, "int4") == w // 2 + 4 * b + 4 * (393 + 393 + 10)
    assert report.curve_bytes(393, "int8") == w + 4 * b + 4 * 3
    assert report.curve_bytes(393, "f32") == 4 * (w + b)


def test_report_topic5_shape(tmp_path, monkeypatch):
    _fake_world(monkeypatch)
    monkeypatch.setattr(report, "rival_width", lambda limit: 128)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "t4.json").write_text(json.dumps(
        {"clip": {"4": {"channel": {"pct": 99.5}}}}))
    t5 = report.topic5(tmp_path, seeds=range(2), widths=(32, 128, 1024), charts=False)
    assert json.loads((tmp_path / "data" / "t5.json").read_text()) == json.loads(json.dumps(t5))
    assert t5["rival"]["width"] == 128 and t5["int4_pct"] == 99.5
    assert set(t5["rival"]["summary"]) >= {"int8_big", "int8_big_row", "float_rival"}
    assert t5["rival"]["winner"] in ("int8_big", "float_rival", "tie")
    pt = t5["curve"]["32"]["int4"]
    assert set(pt) == {"bytes", "acc"} and pt["bytes"] == report.curve_bytes(32, "int4")
    assert set(pt["acc"]) == {"mean", "min", "max"}


def test_topic5_chart(tmp_path, monkeypatch):
    _fake_world(monkeypatch)
    monkeypatch.setattr(report, "rival_width", lambda limit: 128)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "t4.json").write_text(
        json.dumps({"clip": {"4": {"channel": {"pct": 99.5}}}}))
    report.topic5(tmp_path, seeds=range(2), widths=(32, 128, 1024), charts=True)
    assert (tmp_path / "t5_curve.png").exists()
