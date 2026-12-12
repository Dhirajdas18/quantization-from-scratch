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
