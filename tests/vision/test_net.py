"""Spezifikation Schueler-Netz: sieht K Kamerabilder + Tacho-Werte (Tempo, Drehzahl, Gang, Tempolimit, Navi),
gibt dieselben 8 Ausgaenge wie APEX (Lenkung, Gas, Bremse, Kupplung, Runter/Halten/Hoch, Rueckwaerts)."""
import numpy as np
import torch
from vision import net


def tele(**kw):
    t = dict(v=8.33, rpm=4000, maxrpm=8000, gear=2, cap=30, cmd=1,
             t_st=-0.2, t_th=0.4, t_br=0.0, t_cl=0.1, t_sh=1, t_rv=0)
    t.update(kw)
    return t


def test_shapes_and_dtype():
    m = net.Student()
    img = torch.randint(0, 256, (4, net.K, net.H, net.W, 3), dtype=torch.uint8)
    x = net.to_input(img)
    assert x.shape == (4, 3 * net.K, net.H, net.W) and x.dtype == torch.float32 and float(x.max()) <= 1.0
    o = m(x, torch.zeros(4, net.NS))
    assert o.shape == (4, 8)


def test_to_input_frame_order():
    img = torch.zeros((1, 3, net.H, net.W, 3), dtype=torch.uint8)
    img[0, 0] = 10; img[0, 1] = 20; img[0, 2] = 30
    x = net.to_input(img)
    assert torch.allclose(x[0, 0:3], torch.full((3, net.H, net.W), 10 / 255))
    assert torch.allclose(x[0, 6:9], torch.full((3, net.H, net.W), 30 / 255))


def test_reverse_starts_off():
    m = net.Student()
    o = m(torch.rand(2, 3 * net.K, net.H, net.W), torch.zeros(2, net.NS))
    assert float(torch.sigmoid(o[:, 7]).max()) < 0.1


def test_scalars():
    s = net.scalars(tele())
    assert s.shape == (net.NS,) and s.dtype == np.float32
    assert abs(s[0] - 8.33 / 30) < 1e-6 and abs(s[1] - 0.5) < 1e-6
    g = s[2:10]
    assert g.sum() == 1 and g[3] == 1                 # Gang -1,0,1,2.. -> Index gear+1
    assert abs(s[10] - 0.30) < 1e-6
    c = s[11:15]
    assert c.sum() == 1 and c[1] == 1
    r = net.scalars(tele(gear=-1, cmd=9, maxrpm=0))
    assert r[2] == 1 and r[11:15].sum() == 1 and r[11] == 1 and np.isfinite(r).all()


def test_label():
    lab = net.label(tele())
    assert lab.shape == (8,) and lab.dtype == np.float32
    assert np.allclose(lab, [-0.2, 0.4, 0.0, 0.1, 0, 0, 1, 0])
    assert np.allclose(net.label(tele(t_sh=-1, t_rv=1))[4:8], [1, 0, 0, 1])


def test_label_exec_uses_what_apex_did():
    t = tele(x_st=0.3, x_th=0.2, x_br=0.1, x_cl=0.0, x_sh=-1, x_rv=1)
    assert np.allclose(net.label_exec(t), [0.3, 0.2, 0.1, 0.0, 1, 0, 0, 1])


def test_act():
    a = net.act(torch.tensor([0., 0., 0., 0., 5., 0., 0., -4.]))
    assert a["sh"] == -1 and a["rv"] < 0.05 and abs(a["st"]) < 1e-6 and abs(a["th"] - 0.5) < 1e-6
    a = net.act(np.array([10., -10., 10., 0., 0., 0., 3., 0.], np.float32))
    assert a["st"] > 0.99 and a["th"] < 0.01 and a["br"] > 0.99 and a["sh"] == 1 and abs(a["rv"] - 0.5) < 1e-6


def test_bc_loss_parts_and_learning():
    torch.manual_seed(0)
    m = net.Student()
    x = torch.rand(32, 3 * net.K, net.H, net.W)
    s = torch.rand(32, net.NS)
    lab = torch.tensor(np.stack([net.label(tele(t_st=float(np.sin(i)), t_th=(i % 3) / 2, t_sh=(i % 3) - 1)) for i in range(32)]))
    loss0, parts = net.bc_loss(m(x, s), lab)
    assert set(parts) >= {"st", "th", "br", "cl", "sh", "rv"}
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(60):
        loss, _ = net.bc_loss(m(x, s), lab)
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss) < 0.5 * float(loss0)


def test_sample_weights():
    m = net.Student()
    x = torch.rand(4, 3 * net.K, net.H, net.W); s = torch.rand(4, net.NS)
    lab = torch.tensor(np.stack([net.label(tele()) for _ in range(4)]))
    o = m(x, s)
    l1, _ = net.bc_loss(o, lab, w=torch.ones(4))
    l2, _ = net.bc_loss(o, lab)
    assert abs(float(l1) - float(l2)) < 1e-5


def test_save_load_roundtrip(tmp_path):
    m = net.Student()
    p = tmp_path / "s.pt"
    net.save(m, p, {"step": 5})
    m2, meta = net.load(p)
    assert meta["step"] == 5
    x = torch.rand(1, 3 * net.K, net.H, net.W); s = torch.rand(1, net.NS)
    assert torch.allclose(m(x, s), m2(x, s))

def test_default_input_is_320x160_and_old_models_load(tmp_path):
    import torch
    assert (net.W, net.H) == (320, 160)
    m = net.Student()
    o = m(torch.zeros(2, 3 * net.K, net.H, net.W), torch.zeros(2, net.NS))
    assert o.shape == (2, 8) and m.cfg["convs"] == 5
    old = net.Student(h=64, w=128)
    p = tmp_path / "old.pt"
    torch.save({"cfg": {"k": 3, "ns": net.NS, "width": 512}, "state": old.state_dict(), "meta": {}}, p)   # altes Format
    m2, _ = net.load(p)
    assert m2.cfg["h"] == 64 and m2(torch.zeros(1, 9, 64, 128), torch.zeros(1, net.NS)).shape == (1, 8)
