"""Fixed design and checks shared by the recorder and the offline reader."""
import numpy as np

REV = "7fd9bcaf39406aac03b161bef148c10770cc49cc"
TASKS = {
    "weight_classification": "weight_label",
    "hardness_classification": "hardness_label",
    "roughness_classification": "roughness_label",
    "roughness_guided_regrasp": "rough_block_side",
    "empty_can_selection": "empty_can",
}
HELD_OUT = tuple(TASKS)[:2]
SEEDS = range(10)
HZ, STRIDE, HISTORY, HORIZON = 120, 2, 16, 60
TICKS = HORIZON * STRIDE
VIEWS = ("head", "wrist")
PAIR_LABELS = {
    "weight_classification": ("heavy", "light"),
    "hardness_classification": ("hard", "soft"),
    "roughness_classification": ("rough", "smooth"),
    "roughness_guided_regrasp": ("rough", "smooth"),
    "empty_can_selection": ("heavy", "light"),
}
BLOCKS = 10


def paired_seeds(name, block=None):
    """Disjoint layouts across tasks, five pairs per task in each block."""
    i = tuple(TASKS).index(name)
    start = 80000 + 100 * i
    if block is None:
        return range(start, start + 5 * BLOCKS)
    if not 0 <= block < BLOCKS:
        raise ValueError(f"unknown block {block}")
    return range(start + 5 * block, start + 5 * (block + 1))


def attempts(pilot=False, *, screen=False):
    if pilot and screen:
        raise ValueError("pilot and screen are separate sampling plans")
    count = 10 if screen else (1 if pilot else 100)
    for i, task in enumerate(TASKS):
        if screen and task == "weight_classification":
            continue
        for seed in range(i * 100, i * 100 + count):
            yield task, seed


def require(ok, message):
    if not ok:
        raise ValueError(message)


def published_finger_seq(tick):
    """OpenViTac 7fd9bca: exchange_staged sends seq=tick. read_fingers returns
    the stable seqlock header from write_fingers, which UIPC echoes as finger_seq.
    """
    return 2 * tick + 2


def validate(record, task, seed):
    """Row i observes the scene before command i. Last row has no command."""
    r = record
    require(str(r["revision"]) == REV and str(r["task"]) == task
            and int(r["seed"]) == seed, "wrong episode identity")
    t = r["ticks"]
    n = len(t)
    require(n > 1 and np.array_equal(t, np.arange(1, n + 1)), "physics step gap")
    require(np.array_equal(r["source_tick"], t), "stale tactile sample: source_tick")
    require(np.array_equal(r["finger_seq"], published_finger_seq(t)), "UIPC finger sequence mismatch")
    require(np.all(np.diff(r["seq"]) > 0) and r["seq"].shape == (n,), "repeated state")
    require(r["frames"].shape == (n, 2) and np.all(r["frames"] - r["reset_frames"] == t[:, None]),
            "camera update does not match physics")
    relative = (r["camera_times"] - r["reset_times"]) * HZ
    require(relative.shape == (n, 2) and np.allclose(relative, t[:, None], atol=0.05, rtol=0),
            "camera clock drift exceeds 0.05 physics ticks")
    require(r["camera_ticks"].shape == (n, 2) and np.all(r["camera_ticks"] == t[:, None]),
            "camera timestamp does not match physics")
    field = r["field"]
    require(field.ndim == 5 and field.shape[:2] == (n, 2) and field.shape[-1] == 3
            and min(field.shape[2:4]) > 0 and np.isfinite(field).all(), "bad Neote field")
    require(r["contacts"].shape == (n, 2) and (r["contacts"] >= 0).all(), "bad contacts")
    require(r["ee_z"].shape == (n,) and np.isfinite(r["ee_z"]).all(), "bad EE height")
    require(r["actions"].shape == (n - 1, 8) and np.isfinite(r["actions"]).all()
            and r["phase"].shape == (n - 1,), "missing expert log")
    close = np.flatnonzero(r["phase"] == "CloseTo")
    if len(close) == 0:
        return "no_close"
    c = int(close[0])
    require(int(r["rgb_tick"]) == t[c], "RGB not from the pre-command observation")
    for view in VIEWS:
        x = r[view]
        require(x.dtype == np.uint8 and x.ndim == 3 and x.shape[-1] == 3
                and x.max() > x.min(), f"bad {view} RGB")
    if r["contacts"][:c + 1].any():
        return "early_contact"
    if n != c + TICKS + 1:
        return "incomplete"
    return "ok" if r["contacts"][c + 1:].any() else "no_contact"


def window(r):
    """Use only the captured prefix through t0. Decimate relative to t0, no interpolation."""
    c = int(np.flatnonzero(r["phase"] == "CloseTo")[0])
    past = np.arange(c, -1, -STRIDE)[:HISTORY][::-1]
    future = c + STRIDE * np.arange(1, HORIZON + 1)
    ticks = r["source_tick"]
    require(np.array_equal(ticks[future] - ticks[c], np.arange(1, HORIZON + 1) * STRIDE),
            "invalid forecast grid")
    forces = r["field"].sum(axis=(2, 3), dtype=np.float64).reshape(-1, 6).astype("f4")
    history = np.zeros((HISTORY, 6), dtype="f4")
    ages = np.zeros(HISTORY, dtype="f4")
    mask = np.arange(HISTORY) >= HISTORY - len(past)
    history[mask] = forces[past]
    ages[mask] = (ticks[c] - ticks[past]) / HZ
    return history, ages, mask, forces[future]
