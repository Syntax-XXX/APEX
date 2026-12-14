"""Spezifikation Funkprotokoll Python <-> Spiel (UDP, Text, Trenner '|').

Telemetrie (Spiel -> Python):  T|<26 Zahlen in TELE_FIELDS-Reihenfolge, Komma-getrennt>|<Fuehler, Komma-getrennt>
Versuchsende  (Spiel -> Python):  E|<n>|<grund>|<dist>|<zeit>|<crashs>
Aktion        (Python -> Spiel):  A|<seq>|<st>|<th>|<br>|<cl>|<sh>|<rv>|<teacher>
Lehrplan      (Python -> Spiel):  C|<cap>|<eval>
Neustart      (Python -> Spiel):  R|<grund>
"""
import numpy as np
from vision import proto


def tele_sample():
    return dict(n=7, clock=12.5, v=8.2, rpm=3500, maxrpm=8000, gear=2, cap=30, cmd=0,
                t_st=-0.12, t_th=0.4, t_br=0.0, t_cl=0.0, t_sh=0, t_rv=0,
                x_st=-0.1, x_th=0.35, x_br=0.0, x_cl=0.0, x_sh=0, x_rv=0,
                lat=0.3, head=-0.05, prog=250.0, crash=0, off=0, teacher=1)


def test_fields():
    assert len(proto.TELE_FIELDS) == 26
    assert list(proto.TELE_FIELDS[:8]) == ["n", "clock", "v", "rpm", "maxrpm", "gear", "cap", "cmd"]
    assert proto.TELE_FIELDS[-1] == "teacher"


def test_tele_roundtrip():
    t = tele_sample()
    f = np.arange(100, dtype=np.float32) / 100
    msg = proto.encode_tele(t, f)
    assert isinstance(msg, bytes) and msg.startswith(b"T|")
    d = proto.decode(msg)
    assert d["type"] == "T"
    for k in proto.TELE_FIELDS:
        assert abs(d[k] - t[k]) < 1e-3, k
    assert d["feat"].dtype == np.float32 and d["feat"].shape == (100,)
    np.testing.assert_allclose(d["feat"], f, atol=1e-4)


def test_tele_from_lua_style_text():
    nums = ",".join(str(x) for x in range(26))
    d = proto.decode(("T|" + nums + "|0.5,-0.25").encode())
    assert d["n"] == 0 and d["teacher"] == 25 and d["feat"].tolist() == [0.5, -0.25]


def test_end_packet():
    d = proto.decode(proto.encode_end(7, "von der Strasse", 812.4, 95.2, 2))
    assert d["type"] == "E" and d["n"] == 7 and d["reason"] == "von der Strasse" and d["crashes"] == 2
    assert abs(d["dist"] - 812.4) < 1e-3 and abs(d["time"] - 95.2) < 1e-3


def test_reason_pipe_is_escaped():
    d = proto.decode(proto.encode_end(1, "a|b", 1, 1, 0))
    assert d["reason"] == "a/b"


def test_action_encode_clamps():
    d = proto.decode(proto.encode_action(5, st=1.7, th=-0.2, br=0.5, cl=2, sh=3, rv=0.9, teacher=True))
    assert d["type"] == "A" and d["seq"] == 5
    assert d["st"] == 1.0 and d["th"] == 0.0 and d["br"] == 0.5 and d["cl"] == 1.0
    assert d["sh"] == 1 and abs(d["rv"] - 0.9) < 1e-4 and d["teacher"] == 1
    d = proto.decode(proto.encode_action(6, st=-3, th=0.3, br=0, cl=0, sh=-2, rv=0, teacher=False))
    assert d["st"] == -1.0 and d["sh"] == -1 and d["teacher"] == 0


def test_action_wire_format_for_lua():
    # Lua liest sh/teacher mit tonumber; ganze Zahlen auf der Leitung (kein '1.0000')
    m = proto.encode_action(1, 0.1, 0.2, 0.0, 0.0, 1, 0.0, True).decode()
    q = m.split("|")
    assert q[6] == "1" and q[8] == "1"
    assert proto.encode_action(1, 0, 0, 0, 0, 0.2, 0, 0).decode().split("|")[6] == "0"


def test_config_and_reset():
    assert proto.decode(proto.encode_config(cap=40, eval_=True)) == {"type": "C", "cap": 40.0, "eval": 1}
    assert proto.decode(proto.encode_config(cap=30, eval_=False)) == {"type": "C", "cap": 30.0, "eval": 0}
    assert proto.decode(proto.encode_reset("Pruefung bestanden")) == {"type": "R", "reason": "Pruefung bestanden"}


def test_ui_rects():
    d = proto.decode(proto.encode_ui([(10, 20, 300, 400), (1500, 0, 400, 600)]))
    assert d == {"type": "U", "rects": [(10.0, 20.0, 300.0, 400.0), (1500.0, 0.0, 400.0, 600.0)]}
    assert proto.decode(b"U") == {"type": "U", "rects": []}
    assert proto.decode(b"U|1,2,3") is None


def test_cam_rect():
    assert proto.decode(proto.encode_cam((20, 40, 256, 128))) == {"type": "K", "rect": (20.0, 40.0, 256.0, 128.0)}
    assert proto.decode(b"K|1,2,0,5") is None and proto.decode(b"K|1,2") is None


def test_garbage_returns_none():
    for m in [b"", b"X|1|2", b"T|1,2|", b"\xff\xfe", b"A|notanumber", b"E|1|x", b"C|abc|1"]:
        assert proto.decode(m) is None, m
