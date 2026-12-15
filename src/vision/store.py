"""On-disk storage of driving episodes (camera frames + labels)."""

from pathlib import Path
import numpy as np
import json
import shutil


def dir_bytes(path: Path) -> int:
    """Return total size in bytes of all files in that directory."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def prune(root: Path, max_bytes: int):
    """Delete oldest episode directories (by name) until total size <= max_bytes.

    Never deletes the newest (last by name) episode directory.
    Returns list of deleted Paths.
    """
    episodes = sorted(
        [p for p in root.iterdir() if p.is_dir() and (p / "meta.npz").exists()],
        key=lambda p: p.name,
    )
    if not episodes:
        return []
    # never delete the newest
    episodes_to_consider = episodes[:-1]
    deleted: list[Path] = []
    # compute current total size of all episode dirs
    total = sum(dir_bytes(p) for p in episodes)
    for ep in episodes_to_consider:
        if total <= max_bytes:
            break
        total -= dir_bytes(ep)
        shutil.rmtree(ep)
        deleted.append(ep)
    return deleted


class EpisodeWriter:
    """On-disk storage for a single driving episode."""

    def __init__(self, root: Path, name: str, H: int = 64, W: int = 128):
        self.dir = Path(root) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frames_file = open(self.dir / "frames.u8", "ab")
        self.H = H
        self.W = W
        self.scal: list[np.ndarray] = []
        self.label: list[np.ndarray] = []
        self.feat: list[np.ndarray] = []
        self.teacher: list[int] = []
        self.T = 0

    def add(
        self,
        frame: np.ndarray,
        scal: np.ndarray,
        label: np.ndarray,
        feat: np.ndarray,
        teacher: int = 0,
    ):
        """Append one frame and its metadata.

        frame must be uint8 of shape (H, W, 3) else raise ValueError.
        """
        if frame.dtype != np.uint8 or frame.shape != (self.H, self.W, 3):
            raise ValueError(
                f"frame must be uint8 of shape ({self.H}, {self.W}, 3), got {frame.shape} {frame.dtype}"
            )
        self.frames_file.write(frame.tobytes())
        self.scal.append(scal.astype(np.float32))
        self.label.append(label.astype(np.float32))
        self.feat.append(feat.astype(np.float32))
        self.teacher.append(int(teacher))
        self.T += 1

    def close(self, summary: dict):
        """Flush and close the file, write meta.npz and summary.json."""
        self.frames_file.flush()
        self.frames_file.close()
        if self.T == 0:                      # Fahrt ohne ein einziges Bild (Ende direkt nach Abschnitt): nichts speichern
            shutil.rmtree(self.dir, ignore_errors=True)
            return

        # write meta.npz – NOT compressed
        np.savez(
            self.dir / "meta.npz",
            scal=np.stack(self.scal, axis=0),  # (T, NS)
            label=np.stack(self.label, axis=0),  # (T, 8)
            feat=np.stack(self.feat, axis=0),  # (T, NF)
            teacher=np.array(self.teacher, dtype=np.int8),  # (T,)
            H=self.H,
            W=self.W,
        )

        # write summary.json last
        s = dict(summary)
        s["n"] = self.T
        with open(self.dir / "summary.json", "w") as f:
            json.dump(s, f)


class Dataset:
    """Read completed episodes and provide sampled batches."""

    def __init__(self, root: Path, K: int = 3, H: int = 64, W: int = 128):
        self.root = Path(root)
        self.K = K
        self.H = H
        self.W = W
        self.episodes: list[dict] = []
        self.n_samples = 0
        # prefix is a numpy array: prefix[i] = total valid positions from episodes[0..i-1], prefix[0]=0
        self.prefix: np.ndarray = np.array([0], dtype=np.int64)

    def _load_episode(self, ep_dir: Path):
        """Load one episode from directory into memory.

        Returns dict with frames (T,H,W,3 uint8), scal/label/feat/teacher arrays,
        and summary dict.
        """
        meta = np.load(ep_dir / "meta.npz")
        T = int(meta["scal"].shape[0])

        # Bilder NICHT in den RAM laden (30 GB Daten vs. 15 GB RAM): memmap, das OS cached nur was gebraucht wird
        frames_path = ep_dir / "frames.u8"
        frames = np.memmap(frames_path, dtype=np.uint8, mode="r", shape=(T, self.H, self.W, 3))

        episode = {
            "name": ep_dir.name,
            "frames": frames,         # (T, H, W, 3) uint8
            "scal": meta["scal"],     # (T, NS) float32
            "label": meta["label"],   # (T, 8) float32
            "feat": meta["feat"],     # (T, NF) float32
            "teacher": meta["teacher"].astype(np.int8),  # (T,)
            "summary": {},
        }

        # read summary.json
        with open(ep_dir / "summary.json") as f:
            episode["summary"] = json.load(f)

        return episode

    def refresh(self):
        """Scan for new completed episodes and load them.

        Episodes are subdirectories of root that contain both meta.npz and summary.json.
        Already-loaded episodes are skipped.
        """
        # find all completed episode dirs
        all_episodes = sorted(
            [p for p in self.root.iterdir() if p.is_dir() and (p / "meta.npz").exists() and (p / "summary.json").exists()],
            key=lambda p: p.name,
        )
        # determine which are already loaded by name
        loaded_names = {ep["name"] for ep in self.episodes}
        new_episodes = [p for p in all_episodes if p.name not in loaded_names]

        for ep_dir in new_episodes:
            episode = self._load_episode(ep_dir)
            self.episodes.append(episode)

        # recompute prefix counts of valid sample positions as numpy array
        counts = np.int64(0)
        new_prefix = [0]
        for ep in self.episodes:
            T = ep["scal"].shape[0]
            if T >= self.K:
                valid = T - self.K + 1  # positions t in [K-1, T-1]
            else:
                valid = 0
            new_prefix.append(counts + valid)
            counts += valid
        self.prefix = np.array(new_prefix, dtype=np.int64)

        self.n_samples = int(self.prefix[-1])

    def sample(self, B: int, rng: np.random.Generator) -> dict:
        """Draw a batch of B samples uniformly over all valid positions.

        Returns dict with:
            img   uint8 (B, K, H, W, 3) = frames t-K+1..t (oldest first)
            scal  (B, NS) float32
            label (B, 8)  float32
            feat  (B, NF) float32
            teacher (B,) int8
        """
        # pick B uniform positions in [0, n_samples) with replacement
        choices = rng.integers(0, self.n_samples, size=B, dtype=np.int64)

        # map each choice to (episode_idx, local_pos)
        # ep_idx = number of prefix entries strictly less than choice
        # = searchsorted right - 1
        ep_idx = np.searchsorted(self.prefix, choices, side="right") - 1
        # clip to valid range (choices are in [0, n_samples), prefix[-1]=n_samples)
        ep_idx = np.clip(ep_idx, 0, len(self.prefix) - 2)

        local = choices - self.prefix[ep_idx]  # 1..valid_i (1-based within valid range)
        # local=1 means first valid t = K-1, so t = K-1 + local - 1 = K + local - 2
        t = self.K - 1 + local

        # gather batch
        imgs = np.zeros((B, self.K, self.H, self.W, 3), dtype=np.uint8)
        scal_out = np.zeros((B, self.episodes[0]["scal"].shape[1]), dtype=np.float32)
        label_out = np.zeros((B, 8), dtype=np.float32)
        feat_out = np.zeros((B, self.episodes[0]["feat"].shape[1]), dtype=np.float32)
        teacher_out = np.zeros(B, dtype=np.int8)

        for i in range(B):
            ei = int(ep_idx[i])
            ti = int(t[i])
            ep = self.episodes[ei]

            # image window: frames t-K+1 .. t (oldest first)
            win = ep["frames"][ti - self.K + 1 : ti + 1]  # (K, H, W, 3)
            imgs[i] = win

            scal_out[i] = ep["scal"][ti]
            label_out[i] = ep["label"][ti]
            feat_out[i] = ep["feat"][ti]
            teacher_out[i] = int(ep["teacher"][ti])

        return {
            "img": imgs,
            "scal": scal_out,
            "label": label_out,
            "feat": feat_out,
            "teacher": teacher_out,
        }