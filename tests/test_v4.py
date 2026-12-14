"""Spezifikation v4: Rueckwaerts-Ausgang (8. Netz-Ausgang), rv-Spalte im Log, Kritiker mit 5 Aktionen, Bestaetigungsrunde."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.argv = [sys.argv[0], "--once"]
import selftrain as S
import dauertrain as D


def test_net_has_reverse_output():
    net = S.Net(S.NF, 64)
    x = torch.randn(5, S.NF)
    out = net(x)
    assert len(out) == 5 and out[4].shape == (5, 3)          # alte Schnittstelle bleibt
    st, th, br, cl, sh, rv = net.forward_all(x)
    assert rv.shape == (5,) and float(rv.min()) >= 0 and float(rv.max()) <= 1


def test_upgrade_old_7_output_state_keeps_behaviour():
    torch.manual_seed(0)
    old = S.Net(S.NF, 64, nout=7).eval()
    new = S.Net(S.NF, 64).eval()
    new.load_state_dict(S.upgrade_state(old.state_dict()))
    x = torch.randn(7, S.NF)
    with torch.no_grad():
        a, b = old(x), new(x)
        for u, v in zip(a, b):
            assert torch.allclose(u, v, atol=1e-6)
        rv = new.forward_all(x)[5]
    assert float(rv.max()) < 0.05                               # faehrt anfangs nie von sich aus rueckwaerts
    # schon 8 Ausgaenge -> unveraendert
    sd8 = new.state_dict()
    assert S.upgrade_state(sd8)["head.weight"].shape[0] == 8


def _row(n, rv=None, feats=68):
    f = ",".join("0.1" for _ in range(feats))
    s = f"S,{n},apex_v9,0.10,1.0,2.00,0,0.100,0.300,0.000,0.000,1,{f}"
    return s + (f",{rv}" if rv is not None else "") + "\n"


def test_read_runs_rv_column(tmp_path, monkeypatch):
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(S, "GAME", tmp_path)
    S._RC.clear()
    txt = "".join(_row(1) for _ in range(6)) + "END,1,apex_v9,1.0,6.0,Crash,0\n"
    txt += "".join(_row(2, rv) for rv in (0, 0, 1, 1, 1, 0, 0)) + "END,2,apex_v9,1.0,6.0,steht,0\n"
    (tmp_path / "runs" / "run_20261214_100000.csv").write_text(txt)
    eps = S.read_runs()
    assert len(eps) == 2
    assert eps[0]["rv"].tolist() == [0] * 6                     # alte Zeilen ohne Spalte -> 0
    assert eps[1]["rv"].tolist() == [0, 0, 1, 1, 1, 0, 0]
    assert eps[1]["rows"].shape[1] == 8 + S.NF                  # Merkmale unveraendert
    mu, sd = np.zeros(S.NF, np.float32), np.ones(S.NF, np.float32)
    rb, n = D.build_replay(mu, sd)
    assert rb["a"].shape[1] == 5
    assert rb["a"][:, 4].sum().item() == 3
    assert float(rb["p"][6 + 2]) > float(rb["p"][0])            # Rueckwaerts-Momente oefter ueben


def test_critic_and_act5():
    c = D.Critic()
    x, a = torch.randn(4, S.NF), torch.rand(4, D.NA)
    q1, q2 = c(x, a)
    assert q1.shape == (4,)
    net = S.Net(S.NF, 64)
    a5, sh = D.act5(net, x)
    assert a5.shape == (4, 5) and sh.shape == (4, 3)


def test_expand_old_critic_state():
    old = {k: v for k, v in D.Critic().state_dict().items()}
    for k in ("q1.0.weight", "q2.0.weight"):
        old[k] = old[k][:, :S.NF + 4].clone()                   # alter Kritiker: 4 Aktionen
    c = D.Critic()
    c.load_state_dict(D.expand_critic_state(old))
    x, a = torch.randn(3, S.NF), torch.rand(3, 5)
    a0 = a.clone(); a0[:, 4] = 0
    with torch.no_grad():
        # neue Aktions-Spalte hat Gewicht 0 -> rv aendert Q anfangs nicht
        assert torch.allclose(c(x, a)[0], c(x, a0)[0])


def _gen_state(phase, champ, cand, conf=None):
    return {"champion": "apex_v1", "champion_score": None, "version": 5, "history": [], "base": "apex_v1",
            "gen": {"phase": phase, "champ": champ, "cand": cand, "conf": conf or [], "candidate": "apex_v5", "n": 3, "seen": 0}}


def _run_gen(monkeypatch, tmp_path, state):
    saved = {}
    monkeypatch.setattr(S, "GAME", tmp_path)
    monkeypatch.setattr(S, "load_state", lambda: state)
    monkeypatch.setattr(S, "save_state", lambda st: saved.update(st=st))
    monkeypatch.setattr(S, "read_runs", lambda cached=True: [])
    monkeypatch.setattr(S, "set_current", lambda name: None)
    monkeypatch.setattr(S, "prune", lambda st: None)
    monkeypatch.setattr(S, "log", lambda *a: None)
    monkeypatch.setattr(S, "curriculum", lambda st, sc: (st.setdefault("curr", {"ema": sc}), 0.3, 70)[1:])
    (tmp_path / "maxkmh.txt").write_text("70\n")
    import shutil
    monkeypatch.setattr(shutil, "copy", lambda *a: None)
    S.gen_cycle()
    return state


def test_candidate_win_needs_confirmation(monkeypatch, tmp_path):
    st = _run_gen(monkeypatch, tmp_path, _gen_state("cand", [100] * 6, [300] * 6))
    assert st["gen"]["phase"] == "conf" and st["champion"] == "apex_v1"


def test_confirmation_promotes_or_rejects(monkeypatch, tmp_path):
    st = _run_gen(monkeypatch, tmp_path, _gen_state("conf", [100] * 6, [300] * 6, [250] * 6))
    assert st["champion"] == "apex_v5" and st["gen"]["phase"] == "champ"
    st = _run_gen(monkeypatch, tmp_path, _gen_state("conf", [100] * 6, [300] * 6, [20] * 6))
    assert st["champion"] == "apex_v1" and st["gen"]["phase"] == "champ"
