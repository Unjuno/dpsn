import argparse
import json

import pytest
import torch
from torch import nn

from dpsn.core import DenseCollector, Recorder, read_run
from dpsn.__main__ import run, xor_labels


def model_and_probe():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(),
                          nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    probe = torch.tensor([[1., 1.], [-1., 1.], [1., -1.], [-1., -1.]])
    return model, probe


def test_graph_and_measurements():
    model, probe = model_and_probe()
    collector = DenseCollector(model, probe)
    assert len(collector.edges) == 114
    assert len(collector.nodes) == 23
    assert len({e["id"] for e in collector.edges}) == 114
    assert len({n["id"] for n in collector.nodes}) == 23
    names = dict(model.named_parameters())
    for edge, value in zip(collector.edges, collector.weights()):
        assert value == names[edge["parameter"]][tuple(edge["index"])]
    init = collector.frame(0, xor_labels(probe))
    assert init["gradient"] is None and init["delta"] is None
    assert model.training
    assert len(init["activation"]) == 23
    with torch.no_grad():
        hidden = model[1](model[0](probe)).abs().mean(0)
    assert torch.allclose(torch.tensor(init["activation"][2:10]), hidden)
    nn.functional.cross_entropy(model(probe), xor_labels(probe)).backward()
    before = collector.before_step()
    torch.optim.SGD(model.parameters(), lr=.1).step()
    frame = collector.frame(1, xor_labels(probe), before)
    assert torch.equal(torch.tensor(frame["delta"]), collector.weights() - before[0])
    assert torch.allclose(torch.tensor(frame["delta"]), -.1 * before[1], atol=1e-7)
    assert model.training
    assert all(not m._forward_hooks for m in model.modules())


def test_append_only(tmp_path):
    path = tmp_path / "run.jsonl"
    model, probe = model_and_probe()
    c = DenseCollector(model, probe)
    with Recorder(path, c.header({})) as r:
        r.write(c.frame(0, xor_labels(probe)))
        assert len(read_run(path)[1]) == 1
    with path.open("a") as f:
        f.write('{"type":"frame"')
    assert len(read_run(path)[1]) == 1
    with pytest.raises(FileExistsError):
        Recorder(path, c.header({}))


def test_repeatability_and_sampling(tmp_path):
    def record(name):
        path = tmp_path / name
        run(argparse.Namespace(steps=21, every=10, batch=32, seed=42, lr=.01,
                               delay=0, optimizer="adam", out=path, overwrite=False))
        return read_run(path)[1]
    a, b = record("a.jsonl"), record("b.jsonl")
    assert [f["step"] for f in a] == [0, 10, 20, 21]
    for x, y in zip(a, b):
        x.pop("elapsed_s")
        y.pop("elapsed_s")
        assert x == y
        json.dumps(x, allow_nan=False)
