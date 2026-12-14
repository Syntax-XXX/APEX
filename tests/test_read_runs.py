"""Spezifikation: read_runs() liest inkrementell (Cache) und liefert dasselbe wie ein voller Neu-Lesevorgang."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.argv = [sys.argv[0], "--once"]
import selftrain as S


def srow(n, model, t, prog, st=0.1, feats=68):
    f = ",".join(f"{0.01 * i:.4f}" for i in range(feats))
    return f"S,{n},{model},{t:.2f},{prog:.1f},10.00,0,{st:.3f},0.500,0.000,0.000,1,{f}\n"


def end(n, model, t, prog, reason="Crash"):
    return f"END,{n},{model},{t:.2f},{prog:.1f},{reason},0\n"


def episode(n, model, k=8):
    return "".join(srow(n, model, 0.1 * i, 2.0 * i) for i in range(k)) + end(n, model, 0.1 * k, 2.0 * k)


def same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x["model"] == y["model"] and x["reason"] == y["reason"] and x["prog"] == y["prog"]
        assert np.array_equal(x["rows"], y["rows"])


def setup(tmp_path, monkeypatch):
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(S, "GAME", tmp_path)
    S._RC.clear()
    return tmp_path / "runs"


def test_incremental_equals_full(tmp_path, monkeypatch):
    runs = setup(tmp_path, monkeypatch)
    f1 = runs / "run_20261213_220000.csv"
    f1.write_text(episode(1, "apex_v1") + episode(2, "apex_v1"))
    same(S.read_runs(), S.read_runs(cached=False))
    assert len(S.read_runs()) == 2
    # angehaengt, letzte Zeile noch unvollstaendig (Spiel schreibt gerade)
    with open(f1, "a") as f:
        f.write(episode(3, "apex_v2") + srow(4, "apex_v2", 0.0, 0.0) + "S,4,apex_v2,0.1")
    eps = S.read_runs()
    assert len(eps) == 3 and eps[2]["model"] == "apex_v2"
    # Zeile wird fertig geschrieben, Episode 4 endet
    with open(f1, "a") as f:
        f.write("0,1.0,10.00,0,0.000,0.500,0.000,0.000,1," + ",".join("0.0" for _ in range(68)) + "\n")
        f.write("".join(srow(4, "apex_v2", 0.2 + 0.1 * i, 2.0 * i) for i in range(6)) + end(4, "apex_v2", 1.0, 12.0))
    same(S.read_runs(), S.read_runs(cached=False))
    assert len(S.read_runs()) == 4
    assert len(S.read_runs()[3]["rows"]) == 8


def test_new_and_deleted_files(tmp_path, monkeypatch):
    runs = setup(tmp_path, monkeypatch)
    f1 = runs / "run_20261213_220000.csv"
    f2 = runs / "run_20261213_230000.csv"
    f1.write_text(episode(1, "apex_v1"))
    assert len(S.read_runs()) == 1
    f2.write_text(episode(1, "apex_v5") + episode(2, "apex_v5"))
    eps = S.read_runs()
    assert [e["model"] for e in eps] == ["apex_v1", "apex_v5", "apex_v5"]
    same(eps, S.read_runs(cached=False))
    f1.unlink()
    same(S.read_runs(), S.read_runs(cached=False))
    assert len(S.read_runs()) == 2
    assert S.count_ends() == 2


def test_rewritten_smaller_file(tmp_path, monkeypatch):
    runs = setup(tmp_path, monkeypatch)
    f1 = runs / "run_20261213_220000.csv"
    f1.write_text(episode(1, "apex_v1") + episode(2, "apex_v1"))
    assert len(S.read_runs()) == 2
    f1.write_text(episode(7, "apex_v9"))          # kleiner -> von vorn lesen
    eps = S.read_runs()
    assert len(eps) == 1 and eps[0]["model"] == "apex_v9"


def test_bad_rows_filtered(tmp_path, monkeypatch):
    runs = setup(tmp_path, monkeypatch)
    f1 = runs / "run_20261213_220000.csv"
    bad = srow(1, "apex_v1", 0.5, 1.0).replace(",0.000,0.000,1,", ",9.9e17,0.000,1,", 1)
    f1.write_text(episode(1, "apex_v1").replace(end(1, "apex_v1", 0.8, 16.0), bad + end(1, "apex_v1", 0.8, 16.0)))
    eps = S.read_runs()
    assert len(eps) == 1 and len(eps[0]["rows"]) == 8
    same(eps, S.read_runs(cached=False))
