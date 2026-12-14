"""Tiny text protocol over UDP between a game (Lua) and Python.

Fields in all messages are separated by '|'.
"""

import numpy as np

TELE_FIELDS = (
    "n", "clock", "v", "rpm", "maxrpm", "gear", "cap", "cmd",
    "t_st", "t_th", "t_br", "t_cl", "t_sh", "t_rv",
    "x_st", "x_th", "x_br", "x_cl", "x_sh", "x_rv",
    "lat", "head", "prog", "crash", "off", "teacher",
)


def encode_tele(t: dict, feat: np.ndarray) -> bytes:
    """Encode telemetry dict and feature array into a T-message."""
    parts = []
    for name in TELE_FIELDS:
        val = t[name]
        parts.append(f"{val:.4f}")
    feat_str = ",".join(f"{v:.5f}" for v in feat)
    msg = "T|" + ",".join(parts) + "|" + feat_str
    return msg.encode("utf-8")


def encode_end(n, reason, dist, time_, crashes) -> bytes:
    """Encode end-of-experiment message.

    reason: replace '|' by '/' to avoid field splitting.
    """
    reason = str(reason).replace("|", "/")
    msg = f"E|{n}|{reason}|{dist:.5f}|{time_:.5f}|{crashes}"
    return msg.encode("utf-8")


def encode_action(seq, st, th, br, cl, sh, rv, teacher) -> bytes:
    """Encode action message.

    Clamping:
      st  -> [-1, 1]
      th,br,cl,rv -> [0, 1]
      sh    -> int sign of value (-1, 0, 1)
      teacher -> 1 if truthy else 0
    Floats formatted '%.4f'.
    """
    # clamp st to [-1, 1]
    st_clamped = max(-1.0, min(1.0, float(st)))
    # clamp th, br, cl, rv to [0, 1]
    th_clamped = max(0.0, min(1.0, float(th)))
    br_clamped = max(0.0, min(1.0, float(br)))
    cl_clamped = max(0.0, min(1.0, float(cl)))
    rv_clamped = max(0.0, min(1.0, float(rv)))
    # sh: signum clamped to -1..1
    sh = float(sh)
    sh_val = 1 if sh > 0.5 else (-1 if sh < -0.5 else 0)
    # teacher: 1 if truthy else 0
    teacher_int = 1 if teacher else 0
    msg = (
        f"A|{seq}|{st_clamped:.4f}|{th_clamped:.4f}|{br_clamped:.4f}"
        f"|{cl_clamped:.4f}|{sh_val:d}|{rv_clamped:.4f}|{teacher_int:d}"
    )
    return msg.encode("utf-8")


def encode_config(cap, eval_) -> bytes:
    """Encode config message: C|cap|eval (eval 1/0)."""
    msg = f"C|{cap:.4f}|{1 if eval_ else 0}"
    return msg.encode("utf-8")


def encode_ui(rects) -> bytes:
    """U|x,y,w,h|x,y,w,h ... : Flaechen der Spiel-UI-Fenster (werden im Lernbild abgedeckt)."""
    return ("U" + "".join("|%d,%d,%d,%d" % tuple(int(v) for v in r[:4]) for r in rects)).encode("utf-8")


def encode_cam(rect) -> bytes:
    """K|x,y,w,h : wo im Spielfenster das Bild der APEX-Kamera (ohne UI) liegt."""
    return ("K|%d,%d,%d,%d" % tuple(int(v) for v in rect[:4])).encode("utf-8")


def encode_reset(reason: str) -> bytes:
    """Encode reset message: R|reason."""
    msg = f"R|{reason}"
    return msg.encode("utf-8")


def decode(msg: bytes) -> dict | None:
    """Decode a protocol message.

    Returns a dict with parsed fields, or None if the message is malformed.
    Never raises on bad input.
    """
    if not isinstance(msg, bytes) or len(msg) == 0:
        return None

    try:
        text = msg.decode("utf-8")
    except (UnicodeDecodeError, ValueError):
        return None

    parts = text.split("|")
    if not parts:
        return None

    msg_type = parts[0]

    try:
        if msg_type == "T":
            # T|<26 numbers>|<features numbers>
            if len(parts) != 3:
                return None
            nums = parts[1].split(",")
            if len(nums) != 26:
                return None
            try:
                nums = [float(x) for x in nums]
            except ValueError:
                return None
            feat_str = parts[2]
            if feat_str == "":
                feat = np.array([], dtype=np.float32)
            else:
                feat_nums = feat_str.split(",")
                try:
                    feat = np.array([float(x) for x in feat_nums], dtype=np.float32)
                except ValueError:
                    return None
            d = {"type": "T"}
            for i, name in enumerate(TELE_FIELDS):
                d[name] = nums[i]
            d["feat"] = feat
            return d

        elif msg_type == "E":
            # E|n|reason|dist|time|crashes  -> 6 parts
            if len(parts) != 6:
                return None
            try:
                n = int(parts[1])
                reason = parts[2]
                dist = float(parts[3])
                time_ = float(parts[4])
                crashes = int(parts[5])
            except ValueError:
                return None
            d = {
                "type": "E",
                "n": n,
                "reason": reason,
                "dist": dist,
                "time": time_,
                "crashes": crashes,
            }
            return d

        elif msg_type == "A":
            # A|seq|st|th|br|cl|sh|rv|teacher  -> 9 parts (type + 8 fields)
            if len(parts) != 9:
                return None
            try:
                seq = int(parts[1])
                st = float(parts[2])
                th = float(parts[3])
                br = float(parts[4])
                cl = float(parts[5])
                # sh is formatted as %.4f (e.g. 1.0000), need float->int
                sh = int(float(parts[6]))
                rv = float(parts[7])
                teacher = int(float(parts[8]))
            except ValueError:
                return None
            d = {
                "type": "A",
                "seq": seq,
                "st": st,
                "th": th,
                "br": br,
                "cl": cl,
                "sh": sh,
                "rv": rv,
                "teacher": teacher,
            }
            return d

        elif msg_type == "C":
            # C|cap|eval  -> 3 parts
            if len(parts) != 3:
                return None
            try:
                cap = float(parts[1])
                eval_val = int(parts[2])
            except ValueError:
                return None
            d = {"type": "C", "cap": cap, "eval": eval_val}
            return d

        elif msg_type == "K":
            if len(parts) != 2:
                return None
            v = [float(x) for x in parts[1].split(",")]
            if len(v) != 4 or v[2] <= 0 or v[3] <= 0:
                return None
            return {"type": "K", "rect": tuple(v)}

        elif msg_type == "U":
            rects = []
            for p in parts[1:]:
                if p == "":
                    continue
                v = [float(x) for x in p.split(",")]
                if len(v) != 4:
                    return None
                rects.append(tuple(v))
            return {"type": "U", "rects": rects}

        elif msg_type == "R":
            # R|reason  -> 2 parts
            if len(parts) != 2:
                return None
            reason = parts[1]
            d = {"type": "R", "reason": reason}
            return d

        else:
            return None

    except Exception:
        return None