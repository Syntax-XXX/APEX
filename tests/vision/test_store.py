"""Spezifikation Bild-Speicher: je Fahrt ein Ordner mit frames.u8 (roh, uint8 T*H*W*3), meta.npz, summary.json.
Dataset liest nur fertige Fahrten (meta.npz vorhanden), liefert Stapel aus K aufeinanderfolgenden Bildern derselben Fahrt."""
import json
import numpy as np
from vision import store

H, W, NS, NF = 8, 16, 21, 100


def make_ep(root, name, T, base):
    w = store.EpisodeWriter(root, name, H=H, W=W)
    for t in range(T):
        fr = np.full((H, W, 3), (base + t) % 256, np.uint8)
        w.add(fr, np.full(NS, base + t, np.float32), np.full(8, t, np.float32), np.full(NF, t, np.float32), teacher=t % 2)
    w.close({"reason": "Zeitlimit", "dist": 123.0})
    return w.dir


def test_writer_files(tmp_path):
    d = make_ep(tmp_path, "a", 10, 0)
    assert d == tmp_path / "a"
    assert (d / "frames.u8").stat().st_size == 10 * H * W * 3
    m = np.load(d / "meta.npz")
    assert m["scal"].shape == (10, NS) and m["label"].shape == (10, 8) and m["feat"].shape == (10, NF)
    assert m["teacher"].tolist() == [t % 2 for t in range(10)]
    s = json.loads((d / "summary.json").read_text())
    assert s["n"] == 10 and s["reason"] == "Zeitlimit" and s["dist"] == 123.0


def test_writer_rejects_wrong_frame_shape(tmp_path):
    import pytest
    w = store.EpisodeWriter(tmp_path, "a", H=H, W=W)
    with pytest.raises(ValueError):
        w.add(np.zeros((H + 1, W, 3), np.uint8), np.zeros(NS, np.float32), np.zeros(8, np.float32), np.zeros(NF, np.float32))


def test_unfinished_episode_ignored(tmp_path):
    w = store.EpisodeWriter(tmp_path, "x", H=H, W=W)
    for _ in range(5):
        w.add(np.zeros((H, W, 3), np.uint8), np.zeros(NS, np.float32), np.zeros(8, np.float32), np.zeros(NF, np.float32))
    ds = store.Dataset(tmp_path, K=3, H=H, W=W)
    ds.refresh()
    assert ds.n_samples == 0


def test_dataset_counts_and_stacks(tmp_path):
    make_ep(tmp_path, "a", 10, 0)
    make_ep(tmp_path, "b", 5, 100)
    ds = store.Dataset(tmp_path, K=3, H=H, W=W)
    ds.refresh()
    assert ds.n_samples == (10 - 2) + (5 - 2)
    b = ds.sample(64, np.random.default_rng(0))
    assert b["img"].shape == (64, 3, H, W, 3) and b["img"].dtype == np.uint8
    assert b["scal"].shape == (64, NS) and b["label"].shape == (64, 8) and b["feat"].shape == (64, NF)
    assert b["teacher"].shape == (64,)
    for i in range(64):
        v = b["img"][i, :, 0, 0, 0].astype(int)
        s = int(b["scal"][i, 0])
        assert v[2] == s and v[1] == s - 1 and v[0] == s - 2           # aelteste zuerst, letzte = aktuell
        base = 100 if s >= 100 else 0
        assert b["label"][i, 0] == s - base and b["feat"][i, 0] == s - base
        assert s - base >= 2                                           # Stapel nie ueber den Fahrtbeginn hinaus


def test_frames_are_memmapped_not_loaded(tmp_path):
    make_ep(tmp_path, "a", 10, 0)
    ds = store.Dataset(tmp_path, K=3, H=H, W=W)
    ds.refresh()
    assert isinstance(ds.episodes[0]["frames"], np.memmap)


def test_too_short_episode_has_no_samples(tmp_path):
    make_ep(tmp_path, "a", 2, 0)
    ds = store.Dataset(tmp_path, K=3, H=H, W=W)
    ds.refresh()
    assert ds.n_samples == 0


def test_refresh_picks_up_new_episodes(tmp_path):
    make_ep(tmp_path, "a", 10, 0)
    ds = store.Dataset(tmp_path, K=3, H=H, W=W)
    ds.refresh()
    assert ds.n_samples == 8
    make_ep(tmp_path, "b", 10, 0)
    ds.refresh()
    assert ds.n_samples == 16 and len(ds.episodes) == 2


def test_prune_deletes_oldest_by_name(tmp_path):
    for i in range(4):
        make_ep(tmp_path, f"ep{i}", 10, 0)
    size1 = store.dir_bytes(tmp_path / "ep0")
    deleted = store.prune(tmp_path, max_bytes=2 * size1)
    assert [p.name for p in deleted] == ["ep0", "ep1"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ep2", "ep3"]


def test_prune_keeps_newest_even_if_too_big(tmp_path):
    make_ep(tmp_path, "ep0", 10, 0)
    make_ep(tmp_path, "ep1", 10, 0)
    store.prune(tmp_path, max_bytes=1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ep1"]

def test_empty_episode_is_discarded_not_crash(tmp_path):
    from vision import store
    w = store.EpisodeWriter(tmp_path, "leer", H=8, W=16)
    w.close({"reason": "Abschnitt"})                  # Ende-Paket direkt nach einem Abschnitt: 0 Bilder
    assert not (tmp_path / "leer").exists()
