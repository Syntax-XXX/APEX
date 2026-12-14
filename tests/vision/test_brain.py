"""Spezifikation Gehirn-Pakete fuer das Kamera-Netz (muessen in ein UDP-Paket passen, Lua liest sie mit jsonDecode)."""
import json

import numpy as np
import torch

from vision import brain, net


def setup():
    m = net.Student().eval()
    tap = brain.BrainTap(m)
    img = np.random.randint(0, 255, (net.K, net.H, net.W, 3), np.uint8)
    with torch.no_grad():
        o = m(net.to_input(torch.from_numpy(img)[None]), torch.zeros(1, net.NS))[0]
    return m, tap, img, net.act(o)


def test_weights_packet():
    _, tap, _, _ = setup()
    p = tap.weights_packet()
    assert p.startswith(b"W|") and len(p) < 8000             # LuaSocket: max 8192 Bytes je UDP-Paket
    d = json.loads(p[2:])
    assert d["sizes"] == [net.CHANNELS[4], 512, 512, 256, 8] and d["n"] == [16, 24, 24, 24]   # 320x160: 5 Faltungen
    shapes = [(len(m), len(m[0])) for m in d["w"]]
    assert shapes == [(16, 24), (24, 24), (24, 24), (24, 8)]
    assert d["q"] == 9 and max(abs(v) for m in d["w"] for r in m for v in r) == 9
    assert all(isinstance(v, int) for m in d["w"] for r in m for v in r)


def test_acts_packet():
    _, tap, img, a = setup()
    p = tap.acts_packet(a, img[-1])
    assert p.startswith(b"N|") and len(p) < 8000
    d = json.loads(p[2:])
    assert [len(x) for x in d["a"]] == [16, 24, 24, 24]
    assert all(0.0 <= v <= 1.0 for x in d["a"] for v in x)
    assert len(d["on"]) == 4 and 0 <= d["on"][1] <= 512
    assert len(d["o"]) == 8 and sum(d["o"][4:7]) == 1.0
    assert len(bytes.fromhex(d["img"])) == d["iw"] * d["ih"] * 3 == 32 * 16 * 3


def test_selection_prefers_strong_outgoing_weights():
    m, _, _, _ = setup()
    with torch.no_grad():
        m.head[4].weight[:, 7] = 50.0          # Neuron 7 in "Denken 2" sehr wichtig machen
    tap = brain.BrainTap(m)
    assert 7 in tap.sel[3].tolist()

def test_old_small_model_still_works_with_brain():
    m = net.Student(h=64, w=128).eval()
    tap = brain.BrainTap(m)
    d = json.loads(tap.weights_packet()[2:])
    assert d["sizes"][0] == 96 and m.cfg["convs"] == 4
