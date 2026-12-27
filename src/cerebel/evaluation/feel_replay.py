"""继续时把手感还回去（I）：从逐步记录另外拼出每次该喂给模型的五样，和真正喂的比；E 的第一口离线重算一遍（设计见 docs/gen2/resume_feel.md 第 6 节第 3、4 条）。
挑哪几行、哪几样是这里自己写的，不看中间层怎么做；拼成张量用工程里的 build_obs、token_obs。不载入 LIBERO。

    feeds_check(rec, vec, names, cfg)      # 每一次采样都比 → 问题
    recompute(rec, kit, vec)               # 照记录从第一次采样接着算，随机流一路走到换过的那一口，每一口都逐位比 → (算了几口, 问题)
"""
import numpy as np
import torch

from cerebel.evaluation.feel_design import CHUNK, HOLD
from cerebel.evaluation.redirect import digest
from cerebel.obs.libero_goal import build_obs, stack_states, token_obs

HANDS, THINGS = ("eef_pos", "eef_quat", "gripper_qpos"), ("obj_pos", "obj_quat", "site_pos", "fixture_qpos")


def due(rec, s, swapped):
    """第 s 步走完以后采样，该看到的两帧。平常：第 s−1、s 行（一开始只有第 0 行，看两遍）。换过的那次：手是第 t−1、t 行，物体、设施两份都是第 s 行。"""
    row = lambda keys, i: {k: rec[f"state_{k}"][max(i, 0)] for k in keys}
    t = rec["meta"]["t"]
    return [{**row(HANDS, h), **row(THINGS, o)} for h, o in (((t - 1, s), (t, s)) if swapped else ((s - 1, s - 1), (s, s)))]


def fed(frames, vec, names, cfg):
    return {k: v.numpy() for k, v in token_obs(build_obs(stack_states(frames)), vec, names, cfg).items()}


def swap_at(rec):
    """换过的那次是第几步走完以后；按支和手挪了多少另推，不看记录里写的。没有就是 None。"""
    m = rec["meta"]
    if m["arm"] != "E" or len(rec["action_cmd"]) <= m["t"] + HOLD:
        return None
    from cerebel.evaluation.feel_stats import drift
    mm, deg = drift(rec)
    return None if mm > 1000 * m["far"] or deg > m["turn"] else m["t"] + HOLD


def feeds_check(rec, vec, names, cfg, at=...):
    """at：换过的那次是第几步走完以后；不给就另推（门槛正好相等的时候，两种算转角的写法差在最后一位，合成检查自己给）。"""
    m, bad, at = rec["meta"], [], swap_at(rec) if at is ... else at
    if [x["step"] for x in m["feeds"]] != (np.flatnonzero(rec["sampled"]) + 1).tolist():
        return ["喂的次数和逐步记录里采样的步对不上"]
    for x in m["feeds"]:
        s = x["step"] - 1
        want = fed(due(rec, s, s == at), vec, names, cfg)
        d = [k for k in want if x[k] != digest(want[k])]
        if d or x["lent"] != (s == at):
            bad.append(f"第 {s} 步以后采样，喂的和另拼的不同：{d or '换没换记错了'}")
        if m["arm"] != "A" and s == m["t"] + (0 if m["arm"] == "D" else HOLD):
            bad += [f"另存的 {k} 和另拼的不同" for k in want if rec[f"fed_{k}"].tobytes() != want[k].tobytes() or rec[f"fed_{k}"].dtype != want[k].dtype]
    return bad


@torch.no_grad()
def recompute(rec, kit, vec):
    """一次只算一个样本；要和跑批用同一块显卡，不然逐位对不上。"""
    m, bad, n, at = rec["meta"], [], 0, swap_at(rec)
    last = m["t"] + HOLD                                            # 没有换的，也算到继续以后的那一口
    gen = torch.Generator(device=kit.device).manual_seed(m["seed"])
    for i in (np.flatnonzero(rec["sampled"])).tolist():
        if i > last:
            break
        obs = {k: torch.from_numpy(v)[None].to(kit.device) for k, v in fed(due(rec, i, i == at), vec, kit.name_emb, kit.cfg).items()}
        got = kit.policy.predict_action(obs, generator=gen)["action"][0].cpu().numpy()
        use = min(CHUNK, (m["t"] if i < m["t"] else len(rec["action_cmd"])) - i)      # 这一口真的下发了几步：停点切断的，后面几步没有发
        if got[:use].tobytes() != rec["action_policy"][i: i + use].tobytes():
            bad.append(f"第 {i} 步以后那一口，重算的和下发的不同")
        if i == last and got.tobytes() != rec["fed_action"].tobytes():
            bad.append("继续以后第一口，重算的整口和另存的不同")
        n += 1
    return n, bad + ([] if i >= last else ["没有算到继续以后的那一口"])


if __name__ == "__main__":
    from cerebel.evaluation import feel_synth
    feel_synth.main()
