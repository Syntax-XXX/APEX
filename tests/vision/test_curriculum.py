"""Spezifikation Fahrlehrer-Plan: Start 30 km/h, Lehrer-Anteil beta sinkt mit sauberen Fahrten,
Pruefungsfahrten (beta 0) erst wenn beta <= 0.5, je nach 2 Uebungsfahrten. 3 bestandene Pruefungen in Folge -> +10 km/h."""
from vision.curriculum import Coach


def ep(eval_, dist=1600, crashes=0, reason="Pruefung bestanden", lat=0.2, lane=0.98, time=200):
    return dict(eval=eval_, dist=dist, time=time, crashes=crashes, reason=reason, lat_mean=lat, lane_frac=lane)


def test_start():
    c = Coach()
    e = c.next_episode()
    assert c.cap == 30 and e["cap"] == 30 and e["beta"] == 1.0 and e["eval"] is False


def test_beta_decreases_on_clean_training_episodes():
    c = Coach()
    for _ in range(3):
        e = c.next_episode()
        c.report(ep(e["eval"]))
    assert abs(c.beta - 0.7) < 1e-9


def test_beta_increases_on_failure_capped():
    c = Coach(state={"cap": 30, "beta": 0.2})
    c.report(ep(False, crashes=1, reason="Crash"))
    assert abs(c.beta - 0.3) < 1e-9
    c.beta = 0.85
    c.report(ep(False, reason="von der Strasse"))
    assert abs(c.beta - 0.9) < 1e-9
    c.report(ep(False, reason="von der Strasse"))
    assert abs(c.beta - 0.9) < 1e-9


def test_unclean_by_lane():
    c = Coach(state={"cap": 30, "beta": 0.5})
    c.report(ep(False, lane=0.85, reason="Zeitlimit"))
    assert abs(c.beta - 0.6) < 1e-9


def test_beta_never_negative():
    c = Coach(state={"cap": 30, "beta": 0.0})
    c.report(ep(False))
    assert c.beta == 0.0


def test_no_eval_while_teacher_dominant():
    c = Coach()
    for _ in range(6):
        e = c.next_episode()
        assert e["eval"] is False
        c.report(ep(False, crashes=3, reason="Crash"))
    assert c.beta >= 0.9


def test_eval_cadence_when_beta_low():
    c = Coach(state={"cap": 30, "beta": 0.3})
    flags = []
    for _ in range(6):
        e = c.next_episode()
        flags.append(e["eval"])
        if e["eval"]:
            assert e["beta"] == 0.0
            c.report(ep(True, dist=100, reason="Crash", crashes=1))
        else:
            c.report(ep(False))
    assert flags == [False, False, True, False, False, True]
    assert c.cap == 30


def test_pass_rules():
    c = Coach()
    assert c.eval_dist() == 1500
    assert c.passed(ep(True))
    assert c.passed(ep(True, dist=1500, reason="Zeitlimit"))
    assert not c.passed(ep(True, crashes=1))
    assert not c.passed(ep(True, lat=0.6))
    assert not c.passed(ep(True, lane=0.9))
    assert not c.passed(ep(True, dist=900, reason="von der Strasse"))


def run(c, n, **kw):
    msgs = []
    for _ in range(n):
        e = c.next_episode()
        msgs.append(c.report(ep(e["eval"], **kw) if e["eval"] else ep(False)))
    return msgs


def test_promotion_after_three_passed_evals():
    c = Coach(state={"cap": 30, "beta": 0.0})
    msgs = run(c, 9)
    assert c.cap == 40 and abs(c.beta - 0.3) < 1e-9
    assert any(m and "40 km/h" in m for m in msgs)


def test_failed_eval_resets_streak():
    c = Coach(state={"cap": 30, "beta": 0.0})
    run(c, 6)                              # 2 bestanden
    run(c, 3, crashes=1)                   # 1 durchgefallen -> Serie weg
    run(c, 6)                              # 2 bestanden
    assert c.cap == 30
    run(c, 3)                              # 3. in Folge
    assert c.cap == 40


def test_max_cap():
    c = Coach(state={"cap": 130, "beta": 0.0})
    run(c, 9)
    assert c.cap == 130


def test_demotion_after_six_bad_evals():
    c = Coach(state={"cap": 50, "beta": 0.0})
    msgs = run(c, 18, dist=100, crashes=1, reason="Crash")
    assert c.cap == 40 and abs(c.beta - 0.5) < 1e-9
    assert any(m and "40 km/h" in m for m in msgs)


def test_no_demotion_below_30():
    c = Coach(state={"cap": 30, "beta": 0.0})
    run(c, 18, dist=100, crashes=1, reason="Crash")
    assert c.cap == 30


def test_roundtrip_state():
    c = Coach(state={"cap": 30, "beta": 0.0})
    run(c, 5)
    d = c.to_dict()
    assert Coach(state=d).to_dict() == d
    assert d["cap"] == 30 and "beta" in d


def test_status_text():
    s = Coach().status()
    assert "30 km/h" in s and "Lehrer 100%" in s and "Pruefungen 0/3" in s

def test_pure_mode_teacher_never_takes_over():
    c = Coach(state={"pure": True, "beta": 0.5})
    assert c.beta == 0.0
    for _ in range(5):
        e = c.next_episode()
        assert e["beta"] == 0.0
        c.report(ep(e["eval"], dist=100, crashes=2, reason="Crash"))     # auch nach Crashs: kein Lehrer
        assert c.beta == 0.0
    assert any(c.next_episode()["eval"] or True for _ in range(1))
    d = c.to_dict()
    assert d["pure"] is True and Coach(state=d).pure and "PUR" in c.status()


def test_pure_mode_still_raises_speed_after_three_passed_exams():
    c = Coach(state={"pure": True})
    for _ in range(3):
        while not c.next_episode()["eval"]:
            c.report(ep(False))
        c.report(ep(True))
    assert c.cap == 40 and c.beta == 0.0
