"""Spezifikation v5: 32 Fuehler rundherum + Auto-Radar (16 Sektoren) = 100 Eingaenge; alte Zeilen werden aufgefuellt."""
import math
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.argv = [sys.argv[0], "--once"]
import selftrain as S
import dauertrain as D


def v3_row(rays=None, cars=None):
    base = [0.0] * 40
    rays = rays if rays is not None else [1.0] * 16
    cars = cars if cars is not None else [1.0, 0.0, 0.0] * 3
    return base + rays + cars + [0.1, 0.2, 0.0]


def test_nf_is_100():
    assert S.NF == 100 and S.NF_V3 == 68


def test_pad_intermediate_rays_and_free_radar():
    rays = [i / 16 for i in range(16)]
    f = S.pad_row(v3_row(rays=rays), 0, 0, 0)
    assert len(f) == 100 and f[:68] == v3_row(rays=rays)
    mid = f[68:84]
    for j in range(16):
        assert mid[j] == min(rays[j], rays[(j + 1) % 16])        # Zwischenfuehler = naeheres Nachbar-Hindernis
    assert f[84:100] == [1.0] * 16                                # kein Auto -> Radar frei


def sector(ex, ey):
    return int(math.floor(math.atan2(ey, ex) / (math.pi / 8) + 0.5)) % 16


def test_radar_from_three_cars():
    # Auto 10 m vorne, Auto 8 m links (ey>0), Auto 20 m hinten-rechts
    cars = [10 / 50, 0.0, 0.0, 0.0, 8 / 20, 0.0, -14 / 50, -14 / 20, 0.0]
    f = S.pad_row(v3_row(cars=cars), 0, 0, 0)
    radar = f[84:100]
    assert abs(radar[sector(10, 0)] - 10 / 50) < 1e-6 and sector(10, 0) == 0
    assert abs(radar[sector(0, 8)] - 8 / 50) < 1e-6 and sector(0, 8) == 4
    k = sector(-14, -14)
    assert k == 10 and abs(radar[k] - math.hypot(14, 14) / 50) < 1e-6
    assert sum(1 for x in radar if x < 1) == 3


def test_pad_old_40_row():
    f = S.pad_row([0.0] * 40, 0.3, 0.5, 0.0)
    assert len(f) == 100 and f[65:68] == [0.3, 0.5, 0.0] and f[84:] == [1.0] * 16


def test_pad_feats_matches_pad_row():
    rng = np.random.default_rng(1)
    F = rng.uniform(0, 1, size=(6, 68)).astype(np.float32)
    A = rng.uniform(0, 1, size=(6, 4)).astype(np.float32)
    P = S.pad_feats(F, A)
    assert P.shape == (6, 100)
    for i in range(6):
        assert np.allclose(P[i], np.array(S.pad_row(F[i].tolist(), 0, 0, 0), dtype=np.float32), atol=1e-6)
    F40 = rng.uniform(0, 1, size=(4, 40)).astype(np.float32)
    assert S.pad_feats(F40, A[:4]).shape == (4, 100)


def _line(n, nfeat, rv=None):
    f = ",".join("0.5" for _ in range(nfeat))
    s = f"S,{n},apex_v9,0.10,1.0,2.00,0,0.100,0.300,0.000,0.000,1,{f}"
    return s + (f",{rv}" if rv is not None else "") + "\n"


def test_parser_all_row_versions(tmp_path, monkeypatch):
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(S, "GAME", tmp_path)
    S._RC.clear()
    txt = ""
    for n, (nf, rv) in enumerate([(40, None), (68, None), (68, 1), (100, None), (100, 1)], start=1):
        txt += "".join(_line(n, nf, rv) for _ in range(6)) + f"END,{n},apex_v9,1.0,6.0,Crash,0\n"
    (tmp_path / "runs" / "run_20261214_120000.csv").write_text(txt)
    eps = S.read_runs()
    assert len(eps) == 5
    for e in eps:
        assert e["rows"].shape == (6, 8 + 100)
    assert [int(e["rv"][0]) for e in eps] == [0, 0, 1, 0, 1]
    # v3-Zeile mit rv: rv darf NICHT als Merkmal 69 gelesen werden
    assert eps[2]["rows"][0, 8 + 68] == 0.5                       # Zwischenfuehler aus Nachbarn (0.5)
    assert eps[2]["rows"][0, 8 + 84] == 1.0                       # Radar frei (Auto-Merkmale 0.5 -> 25 m? s.u.)


def test_expand_critic_features():
    torch.manual_seed(0)
    na = D.NA
    old = {k: v.clone() for k, v in D.Critic().state_dict().items()}
    for k in ("q1.0.weight", "q2.0.weight"):
        w = old[k]
        old[k] = torch.cat([w[:, :68], w[:, S.NF:]], 1).clone()   # alter Kritiker: 68 Merkmale + 5 Aktionen
    c = D.Critic()
    c.load_state_dict(D.expand_critic_state(old, nf_old=68))
    x, a = torch.randn(3, S.NF), torch.rand(3, na)
    x2 = x.clone(); x2[:, 68:] = torch.randn(3, S.NF - 68)
    with torch.no_grad():
        assert torch.allclose(c(x, a)[0], c(x2, a)[0], atol=1e-6)  # neue Merkmale anfangs ohne Einfluss
        # Aktions-Spalten richtig verschoben: gleiche Q wie alter Kritiker auf alten Merkmalen
        z = torch.cat([x[:, :68], a], 1)
        q_old = torch.nn.functional.linear(z, old["q1.0.weight"], old["q1.0.bias"])
        q_new = torch.nn.functional.linear(torch.cat([x, a], 1), c.state_dict()["q1.0.weight"], c.state_dict()["q1.0.bias"])
        assert torch.allclose(q_old, q_new, atol=1e-5)
