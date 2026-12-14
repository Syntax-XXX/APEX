"""Spezifikation: Netze verbreitern ohne Verhalten zu aendern (neue Neuronen: zufaellige Eingaenge, Ausgang 0)."""
import sys, json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.argv = [sys.argv[0], "--once"]
import selftrain as S
import dauertrain as D
import widen as W


def test_widen_actor_keeps_outputs_and_new_neurons_learn():
    torch.manual_seed(0)
    old = S.Net(S.NF, 256).eval()
    new = S.Net(S.NF, 1024)
    new.load_state_dict(W.widen_actor_state(old.state_dict(), 256, 1024))
    new.eval()
    x = torch.randn(64, S.NF) * 3
    with torch.no_grad():
        for a, b in zip(old.forward_all(x), new.forward_all(x)):
            assert torch.allclose(a, b, atol=1e-5)
    # neue Neuronen sind aktiv und ihre Ausgangsgewichte bekommen Gradienten (sonst lernen sie nie)
    out = new.forward_all(x)
    (out[0].sum() + out[1].sum() + out[4].sum() + out[5].sum()).backward()
    assert new.head.weight.grad[:, 128:].abs().sum() > 0
    assert new.body[0].weight.shape == (1024, S.NF) and new.head.weight.shape == (8, 512)


def test_widen_critic_keeps_q():
    torch.manual_seed(1)
    old = D.Critic(256)
    new = D.Critic(1024)
    new.load_state_dict(W.widen_critic_state(old.state_dict(), 256, 1024))
    x, a = torch.randn(16, S.NF), torch.rand(16, D.NA)
    with torch.no_grad():
        for q_old, q_new in zip(old(x, a), new(x, a)):
            assert torch.allclose(q_old, q_new, atol=1e-5)


def test_dauertrain_defaults():
    assert D.CRIT_W == 1024 and D.BATCH == 2048
    assert D.Critic().q1[0].weight.shape == (1024, S.NF + D.NA)


def test_export_rounded_small_and_exact_enough(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "GAME", tmp_path)
    root = tmp_path / "root"; (root / "models").mkdir(parents=True); (root / "data").mkdir()
    (root / "data" / "feature_spec.json").write_text("{}")
    monkeypatch.setattr(S, "ROOT", root)
    net = S.Net(S.NF, 256).eval()
    mu, sd = np.zeros(S.NF, np.float32), np.ones(S.NF, np.float32)
    S.export(net, mu, sd, "apex_test")
    d = json.load(open(tmp_path / "apex_test.json"))
    # Lua-gleiche Vorwaertsrechnung mit den gerundeten Gewichten
    x = np.random.default_rng(0).normal(size=S.NF)
    h = x
    for i, l in enumerate(d["layers"]):
        h = np.array(l["W"]) @ h + np.array(l["b"])
        if i < len(d["layers"]) - 1:
            h = np.maximum(h, 0)
    with torch.no_grad():
        ref = net.head(net.body(torch.tensor(x, dtype=torch.float32)[None]))[0].numpy()
    assert np.abs(h - ref).max() < 1e-3
    raw = (tmp_path / "apex_test.json").read_text()
    assert "0.0000000" not in raw            # keine 17-stelligen Zahlen mehr
