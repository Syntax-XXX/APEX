"""Spezifikation: Selbstbefreiung - Crash ist ein Ereignis (Spalte ev) statt Versuchs-Ende; Strafe im Moment des Crashs."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.argv = [sys.argv[0], "--once"]
import selftrain as S
import dauertrain as D


def _line(n, rv, ev, prog):
    f = ",".join("0.5" for _ in range(S.NF))
    return f"S,{n},apex_v9,{prog / 10:.2f},{prog:.1f},5.00,0,0.100,0.300,0.000,0.000,1,{f},{rv},{ev}\n"


def _setup(tmp_path, monkeypatch, txt):
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(S, "GAME", tmp_path)
    S._RC.clear()
    (tmp_path / "runs" / "run_20261214_200000.csv").write_text(txt)
    return S.read_runs()


def test_parser_reads_event_column(tmp_path, monkeypatch):
    txt = "".join(_line(1, 0, 1 if i == 20 else 0, i * 2.0) for i in range(40)) + "END,1,apex_v9,4.0,80.0,festgefahren,0\n"
    eps = _setup(tmp_path, monkeypatch, txt)
    assert len(eps) == 1 and eps[0]["rows"].shape == (40, 8 + S.NF)
    assert eps[0]["ev"].tolist() == [1 if i == 20 else 0 for i in range(40)]
    assert eps[0]["rv"].sum() == 0


def test_old_rows_have_no_events(tmp_path, monkeypatch):
    f = ",".join("0.5" for _ in range(S.NF))
    txt = "".join(f"S,1,apex_v9,0.1,{i}.0,5.00,0,0.1,0.3,0,0,1,{f},1\n" for i in range(8)) + "END,1,apex_v9,1,8,Crash,0\n"
    eps = _setup(tmp_path, monkeypatch, txt)
    assert eps[0]["ev"].tolist() == [0] * 8 and eps[0]["rv"].tolist() == [1] * 8


def test_crash_event_costs_reward_and_score(tmp_path, monkeypatch):
    txt = "".join(_line(1, 0, 1 if i == 20 else 0, i * 2.0) for i in range(40)) + "END,1,apex_v9,4.0,80.0,Zeitlimit,0\n"
    txt += "".join(_line(2, 0, 0, i * 2.0) for i in range(40)) + "END,2,apex_v9,4.0,80.0,Zeitlimit,0\n"
    eps = _setup(tmp_path, monkeypatch, txt)
    assert S.ep_score(eps[0]) < S.ep_score(eps[1]) - 40          # Crash kostet Punkte in der Bewertung
    mu, sd = np.zeros(S.NF, np.float32), np.ones(S.NF, np.float32)
    rb, _ = D.build_replay(mu, sd)
    r = rb["r"].cpu().numpy()
    # Episode 1, Moment kurz vor/beim Crash: deutlich negative Rueckgabe; gleiche Stelle in Episode 2 positiv
    assert r[20] < -10 and r[40 + 20] > 0
    p = rb["p"].cpu().numpy()
    assert p[15] > p[40 + 15]                                       # die Sekunden vor dem Crash oefter ueben


def test_new_end_reasons_have_penalties():
    for k in ("Wrack", "festgefahren", "weit weg"):
        assert any(k.startswith(x) or x.startswith(k) for x in S.PENALTY), k
