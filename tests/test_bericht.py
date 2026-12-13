"""Spezifikation fuer src/bericht.py (Morgenbericht aus logs/selftrain.log)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import bericht as B

LOG = """\
22:26:16 Versuch fertig: apex_v295 (alt) | 2198 m in 169 s | Crash | Punkte 2160
22:26:31 Versuch fertig: apex_v293 (Champion) | 249 m in 27 s | Motor springt nicht an | Punkte 222
22:26:44   Generation 21: Champion apex_v293 2/6
22:27:46 Dauer-Stand nach 20261 Schritten -> Herausforderer apex_v296 | Q-Fehler 2.565
22:28:28 Versuch fertig: apex_v296 (Herausforderer) | 263 m in 31 s | falsche Richtung | Punkte -12
23:54:21 NEUER CHAMPION apex_v301: 399 vs 75 (alt apex_v299)
00:10:02 Herausforderer apex_v302 verworfen: 52 vs Champion 227
00:11:00 Versuch fertig: apex_v301 (Champion) | 1359 m in 117 s | Crash | Punkte 1337
00:12:00 Lehrplan: Tempolimit jetzt 61 km/h
kaputte zeile ohne format
"""


def test_parse_attempts():
    d = B.parse_log(LOG.splitlines())
    a = d["attempts"]
    assert len(a) == 4
    assert a[0] == {"time": "22:26:16", "model": "apex_v295", "role": "alt", "dist": 2198, "secs": 169,
                    "reason": "Crash", "score": 2160}
    assert a[2]["score"] == -12 and a[2]["reason"] == "falsche Richtung"
    assert a[3]["role"] == "Champion"


def test_parse_champions_and_rejects():
    d = B.parse_log(LOG.splitlines())
    assert d["champions"] == [{"time": "23:54:21", "model": "apex_v301", "score": 399, "old": "apex_v299"}]
    assert d["rejected"] == [{"time": "00:10:02", "model": "apex_v302", "score": 52, "champ_score": 227}]
    assert d["speed_limits"] == [{"time": "00:12:00", "kmh": 61}]


def test_summary():
    d = B.parse_log(LOG.splitlines())
    s = B.summary(d)
    assert s["n_attempts"] == 4
    assert s["best_dist"] == 2198 and s["best_model"] == "apex_v295"
    assert s["reasons"] == {"Crash": 2, "Motor springt nicht an": 1, "falsche Richtung": 1}
    assert s["n_new_champions"] == 1 and s["n_rejected"] == 1
    assert s["last_champion"] == "apex_v301"
    assert s["avg_dist_first_half"] == (2198 + 249) / 2
    assert s["avg_dist_second_half"] == (263 + 1359) / 2


def test_write_report(tmp_path):
    log = tmp_path / "selftrain.log"
    log.write_text(LOG)
    md, png = B.write_report(log, tmp_path)
    assert png.exists() and png.stat().st_size > 5000 and png.read_bytes()[:4] == b"\x89PNG"
    text = md.read_text()
    assert "apex_v301" in text and "2198 m" in text and "Crash" in text
