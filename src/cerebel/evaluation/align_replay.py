"""对准（J）：从逐步记录另外拼出每次该喂给模型的五样，和真正喂的逐位比；老地方从示教另算（设计见 docs/gen2/align.md 第 6 节第 3、7 条）。不载入 LIBERO。

    feeds_check(rec, vec, names, cfg)      # 每一次采样都比 → 问题
    old_places(cfg)                        # {指令: [要抓的 x, y, 目的地 x, y]}，毫米，只用训练那 48 条
"""
import numpy as np

from cerebel.evaluation import align_design as ad
from cerebel.evaluation.align_stats import FED, walk
from cerebel.evaluation.redirect import digest
from cerebel.obs.libero_goal import build_obs, stack_states, token_obs

KEYS = ("obj_pos", "obj_quat", "site_pos", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos")


def due(rec, s, books):
    """第 s 步走完以后采样，该看到的两帧。只有对准要减：手、要抓的减手已经挪了多少，目的地（连同一件设施的标记点）减它自己的偏差。"""
    m, frames = rec["meta"], [{k: rec[f"state_{k}"][max(i, 0)].copy() for k in KEYS} for i in (s - 1, s)]
    if m.get("way") != ad.ALIGN:
        return frames
    j, (_, hand, goal) = ad.JOBS[m["instr"]], [b for b in books if b[0] <= s][-1]
    names, sites = m["state_objects"], m["state_sites"]
    for f in frames:
        f["eef_pos"][:2] = f["eef_pos"][:2] - hand
        f["obj_pos"][names.index(j.thing), :2] = f["obj_pos"][names.index(j.thing), :2] - hand
        for key, i in [("site_pos", sites.index(x)) for x in j.sites] or [("obj_pos", names.index(j.goal))]:
            f[key][i, :2] = f[key][i, :2] - goal
    return frames


def fed(frames, vec, names, cfg):
    return {k: v.numpy() for k, v in token_obs(build_obs(stack_states(frames)), vec, names, cfg).items()}


def feeds_check(rec, vec, names, cfg):
    m, bad, books = rec["meta"], [], walk(rec)["books"] if "way" in rec["meta"] else []
    if [x["step"] for x in m["feeds"]] != (np.flatnonzero(rec["sampled"]) + 1).tolist():
        return ["喂的次数和逐步记录里采样的步对不上"]
    for i, x in enumerate(m["feeds"]):
        s = x["step"] - 1
        want = fed(due(rec, s, books), vec, names, cfg)
        d = [k for k in FED if x[k] != digest(want[k])]
        d += [k for k, v in (("fed_hand", want["proprio"]), ("fed_things", want["objects"][..., :3]), ("fed_sites", want["sites"][..., :3])) if rec[k][i].tobytes() != v.tobytes() or rec[k].dtype != v.dtype]
        bad += [f"第 {s} 步以后采样，喂的和另拼的不同：{d}"] if d else []
    return bad


TASKS = {1: "put_the_bowl_on_the_stove", 2: "put_the_wine_bottle_on_top_of_the_cabinet", 7: "put_the_cream_cheese_in_the_bowl", 9: "put_the_bowl_on_the_plate"}


def old_places(cfg):
    """训练那 48 条（每个任务留 2 条，种子 42）示教第一帧的平均，直接读原始的位置，毫米。"""
    import h5py

    from cerebel.data.libero_goal import load_segments, split_by_demo
    from cerebel.envs.libero.specs import OBJECTS, SITES
    train, out = split_by_demo(load_segments(cfg)[0], 2, 42)[0], {}
    with h5py.File(cfg.states_path, "r") as f:
        for k, t in TASKS.items():
            j, demos = ad.JOBS[k], [s["demo"] for s in train if s["task"] == t]
            at = lambda g, o: g["site_pos"][0, SITES.index(o), :2] if o in SITES else g["obj_pos"][0, OBJECTS.index(o), :2]
            a = np.array([np.r_[at(f[t][d], j.thing), at(f[t][d], j.goal)] for d in demos])
            if len(a) != 48:
                raise SystemExit(f"{t} 的训练示教有 {len(a)} 条，应为 48")
            out[k] = 1000 * a.mean(0)
    return out


def places_check(old):
    """写死的老地方和另算的差不到 0.01 毫米 → (问题, 差最多几毫米)。"""
    gap = {k: float(np.abs(1000 * np.concatenate(ad.JOBS[k].old) - v).max()) for k, v in old.items()}
    return [f"#{k} 老地方差 {v:.4f} 毫米" for k, v in gap.items() if not v < 0.01], max(gap.values())


if __name__ == "__main__":
    from cerebel.config import Config
    print(places_check(old_places(Config())))
