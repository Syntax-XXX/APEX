"""Spezifikation Pruefungs-Loop: APEX (Sensoren) faehrt + trainiert, das Kamera-Netz lernt mit. Alle 40 min faehrt das
Kamera-Netz pur (2 Pruefungsfahrten). Nicht bestanden -> weiter Mitlernen. Bestanden -> ab da faehrt das Kamera-Netz."""
from vision.exam import ExamLoop


def ok(**kw):
    e = dict(dist=1500, crashes=0, lat_mean=0.3, lane_frac=0.95, reason="Pruefung bestanden")
    e.update(kw)
    return e


def test_starts_watching_and_schedules_first_exam():
    x = ExamLoop(now=1000)
    assert x.phase == "watch" and x.next_exam == 1000 + 40 * 60


def test_no_exam_before_time_or_without_trained_model():
    x = ExamLoop(now=0)
    assert x.tick(now=100, model_ready=True) is None
    assert x.tick(now=40 * 60 + 1, model_ready=False) is None
    assert x.tick(now=40 * 60 + 1, model_ready=True) == "exam" and x.phase == "exam" and x.runs == []


def test_failed_exam_goes_back_to_watch_and_reschedules():
    x = ExamLoop(now=0)
    x.tick(now=2400, model_ready=True)
    assert x.report(ok(crashes=1), now=2600) == "watch"
    assert x.phase == "watch" and x.next_exam == 2600 + 2400 and x.history[-1]["passed"] is False


def test_two_passes_switch_to_vision_driving_for_good():
    x = ExamLoop(now=0)
    x.tick(now=2400, model_ready=True)
    assert x.report(ok(), now=2600) is None and x.phase == "exam"          # 1/2
    assert x.report(ok(), now=2800) == "drive" and x.phase == "drive"
    assert x.tick(now=99999, model_ready=True) is None and x.phase == "drive"


def test_pass_rules():
    x = ExamLoop(now=0)
    assert x.passed(ok())
    assert not x.passed(ok(dist=1400))
    assert not x.passed(ok(lat_mean=0.6))
    assert not x.passed(ok(lane_frac=0.8))
    assert not x.passed(ok(crashes=1))


def test_abort_rules_during_exam():
    x = ExamLoop(now=0)
    assert x.abort({"crash": 1, "clock": 10, "prog": 50}) == "Pruefung nicht bestanden (Crash)"
    assert x.abort({"crash": 0, "clock": 400, "prog": 900}) == "Pruefung nicht bestanden (zu langsam)"
    assert x.abort({"crash": 0, "clock": 100, "prog": 1500}) == "Pruefung bestanden"
    assert x.abort({"crash": 0, "clock": 100, "prog": 800}) is None


def test_roundtrip_state():
    x = ExamLoop(now=0)
    x.tick(now=2400, model_ready=True)
    x.report(ok(), now=2600)
    y = ExamLoop(state=x.to_dict(), now=5000)
    assert y.to_dict() == x.to_dict()


def test_status_text():
    x = ExamLoop(now=0)
    assert "Pruefung in 40 min" in x.status(now=0)
    x.tick(now=2400, model_ready=True)
    assert "PRUEFUNG" in x.status(now=2400) and "1/2" in x.status(now=2400)

def test_rotation_alternates_vision_and_apex():
    ex = ExamLoop(state={"phase": "drive", "rotate": 100, "switch_at": 100}, now=0)
    assert ex.tick(50, True) is None and "APEX wieder in 1 min" in ex.status(50)
    assert ex.tick(100, True) == "switch" and ex.phase == "watch" and ex.switch_at == 200
    assert ex.tick(150, True) is None and "Kamera-Netz wieder in" in ex.status(150)
    assert ex.tick(200, False) is None and ex.phase == "watch"          # ohne Modell bleibt APEX dran
    assert ex.tick(201, True) == "switch" and ex.phase == "drive"
    st = ExamLoop(state=ex.to_dict(), now=999)
    assert st.rotate == 100 and st.switch_at == ex.switch_at and st.phase == "drive"


def test_no_rotation_by_default_keeps_exam_loop():
    ex = ExamLoop(now=0)
    assert ex.rotate == 0 and ex.tick(10 ** 9, True) == "exam"

def test_rotation_status_says_why_camera_net_waits():
    ex = ExamLoop(state={"phase": "watch", "rotate": 100, "switch_at": 100}, now=0)
    assert "wieder in" in ex.status(50, "5k/8k Bilder")
    s = ex.status(150, "5k/8k Bilder, 3000/3000 Lernschritte")
    assert "sobald bereit" in s and "5k/8k" in s
    assert "wieder in" in ex.status(150, None)
