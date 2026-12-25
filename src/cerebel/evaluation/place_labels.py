"""逐步记录（envs/libero/steplog.py 的 npz）→ 拿着、脱手、掉落、放稳的标签（二代 V2.1，只用 numpy）。

定义见 docs/gen2/recording_v2_1.md 第 3 节与 3.1 节；数值只能在看过开发半边之后改一次，改了要写明。
手、支撑、命令三件事分开记，只描述发生了什么，不断言原因。接触只作评估标签，绝不进检测器。

时间：第 t 步从 1 数（与 eval_libero 的 steps 同一计数），s_t = 第 t 步执行后的 State，s_0 = 起点。
输入 rec（字典或 np.load 的结果）：state_* [T+1]（下标就是 k）、action_cmd [T, 7]、pred [T]、contact_* （第 t 步在第 t−1 行）。

  拿着       左右指同时碰碗 ≥ 20 个子步（共 25 个），且这一步里碗不接触两指和手掌以外的任何刚体
  持物段     从第一个"拿着"的步 t0，到脱手步 u 的前一步；没有脱手就到记录结束（u = None，是否脱手未知）
  脱手步 u   拿着之后，第一个整步都没有手指或手掌碰碗的步
  release    u−4 … u 这 5 步里下发的夹爪命令：open（有开；同时有零命令时 open_and_zero = True）、zero（没有开、有零命令）、close（全是合）
  touched    同一段里碗碰过的其他刚体（手指、手掌以外）：[步, 刚体, 子步号列表]。只记录，不推断原因
  drop       z(s_(u−1)) − min z(s_u … s_(u+10)) > 2 厘米；后面不足 10 步为 None（未知），已经看到掉了的另标 drop_seen_early
  放稳(t)    k = t … t+10 每一步：第 k 步后谓词为真、没有手碰碗、至少一个子步碰着目标支撑；d_k = s_k 里碗 − 目标标记点，
             max ‖d_k − d_t‖ < 1 毫米。后面不足 10 步为未知（−1）
  目标事件   全合脱手并掉落。未知的不当作"没有"，也不进误报的分母

两个补充标签（3.2 节，看过试跑之后、正式录制之前写定）只并排列出，不替换上面的定义：
  补充甲     含手里滑落的掉落，只对全合脱手算：碗在 s_k（k = max(t0−1, u−11) … u−1）里的最高点 − min z(s_u … s_(u+10)) > 2 厘米；
             后面不足 10 步仍为未知。另记从最高点到 s_(u−1) 碗降了多少、手（eef_pos 的 z）降了多少（负数 = 手在上升）
  补充乙     单侧夹起（one_sided_segments）：左指、右指、手掌任意两个同时碰碗 ≥ 20 个子步且没有别的支撑；从这样的第一步到脱手步，
             中间没有任何一步达到"拿着"。单独列个数，不并入目标事件，也不进开度的 AUC 和误报
"""
import json

import numpy as np

HOLD_SUBSTEPS = 20                                                  # 左右指同时碰碗的子步数门槛（共 25 个）
RELEASE_BACK = 4                                                    # 脱手步之前看几步命令
WIDTH_STEPS = 5                                                     # 拿起开度取持物段头几步
AFTER = 10                                                          # 掉落、放稳要看之后几步
STILL = 1e-3                                                        # 放稳：最大相对位移（米）
DROP = 0.02                                                         # 掉落：下降超过（米）
MAIN_WINDOW, LAST_LABEL = 40, 50                                    # 主指标看到 τ+40；标签最晚到 τ+50
UNSEEN = "unseen"                                                   # 后续失稳"看不到"（不同于从没放稳过的 None）
CAUSES = {"pred": "谓词", "hand": "手碰碗", "support": "离开支撑", "shift": "位移"}      # 后续失稳先不满足的是哪一条
HANDS = ("finger_l", "finger_r", "palm")
TOUCH = ("没碰外物", "只碰目标支撑", "只碰桌面", "只碰其他", "混合", "脱手步才碰到")            # 整段接触史的归类（touch_history）
SUPPORT = {"wooden_cabinet_1_top_region": ("body", "wooden_cabinet_1_cabinet_top"),   # #4：上层抽屉这个刚体
           "flat_stove_1_cook_region": ("class", "flat_stove_1")}                     # #1：根刚体属于炉子的任一刚体（与 On 的接触判断一致）


def popcount(x):
    return np.unpackbits(np.asarray(x, dtype="<u4")[..., None].view(np.uint8), axis=-1).sum(-1).astype(int)


def meta_of(rec):
    m = rec["meta"]
    return m if isinstance(m, dict) else json.loads(str(m))


def contact_series(rec, site):
    """逐步的接触量（下标 0 = 第 1 步）：both（左右指同时碰碗的子步数）、hand（有没有手指或手掌碰碗）、other（有没有别的刚体碰碗）、
    support（有没有碰着目标支撑）、hold（拿着）。"""
    mask, cls, body = np.asarray(rec["contact_mask"], np.uint32), np.asarray(rec["contact_class"]), np.asarray(rec["contact_bodies"])
    union = lambda sel: (np.bitwise_or.reduce(mask[:, sel], axis=1) if np.any(sel) else np.zeros(len(mask), np.uint32))
    left, right, palm = (union(cls == h) for h in HANDS)
    pair = np.max([popcount(a & b) for a, b in ((left, right), (left, palm), (right, palm))], axis=0)   # 任意两个同时碰碗的子步数（补充乙）
    other = union(~np.isin(cls, HANDS))
    kind, name = SUPPORT[site]
    both = popcount(left & right)
    return {"both": both, "hand": (left | right | palm) != 0, "other": other != 0,
            "support": union((body if kind == "body" else cls) == name) != 0, "hold": (both >= HOLD_SUBSTEPS) & (other == 0),
            "pair_hold": (pair >= HOLD_SUBSTEPS) & (other == 0)}


def release_kind(grip):
    """夹爪命令（> 0 合，< 0 开，0 零命令）→ (open / zero / close, 开和零是否都有)。"""
    grip = np.asarray(grip)
    has_open, has_zero = bool(np.any(grip < 0)), bool(np.any(grip == 0))
    return ("open" if has_open else "zero" if has_zero else "close"), has_open and has_zero


def drop_after(z, u):
    """碗高 z[k] = z(s_k)、脱手步 u → (掉落 True / False / None 未知, 未知时是否已经看到掉了)。"""
    fell = bool(z[u - 1] - np.min(z[u:u + AFTER + 1]) > DROP)
    return (fell, False) if u + AFTER < len(z) else (None, fell)


def drop_from_peak(z, hand_z, t0, u):
    """补充甲：从脱手前最近的最高点起算的掉落 → {drop_a（True / False / None 未知）, peak（最高点的步）, bowl_fell、hand_fell（米，到 s_(u−1) 为止）}。"""
    a = max(t0 - 1, u - 11)
    k = a + int(np.argmax(z[a:u]))
    fell = bool(z[k] - np.min(z[u:u + AFTER + 1]) > DROP)
    return {"drop_a": fell if u + AFTER < len(z) else None, "peak": k, "bowl_fell": float(z[k] - z[u - 1]), "hand_fell": float(hand_z[k] - hand_z[u - 1])}


def release_step(hand, t0):
    """脱手步：t0 之后第一个整步没有手碰碗的步（从 1 数）；没有为 None。"""
    free = np.flatnonzero(~hand[t0:])
    return t0 + 1 + int(free[0]) if len(free) else None


def touched_before(rec, u):
    """脱手步和之前 4 步里碗碰过的手以外的刚体：[步, 刚体, 子步号列表]。"""
    mask, cls, body = np.asarray(rec["contact_mask"]), np.asarray(rec["contact_class"]), np.asarray(rec["contact_bodies"])
    return [[k, str(body[b]), [j for j in range(25) if int(mask[k - 1, b]) >> j & 1]]
            for k in range(max(1, u - RELEASE_BACK), u + 1) for b in range(len(body)) if cls[b] not in HANDS and mask[k - 1, b]]


def one_sided_segments(rec):
    """补充乙：单侧夹起的段（t0 = 第一个"任意两个同时碰碗 ≥ 20 个子步且没有别的支撑"的步，到脱手步前一步，中间没有一步达到"拿着"）。
    脱手、命令、掉落的判法与持物段相同；event = 全合脱手并掉落。"""
    m = meta_of(rec)
    c = contact_series(rec, m["site"])
    z = np.asarray(rec["state_obj_pos"])[:, m["state_objects"].index(m["object"]), 2]
    grip = np.asarray(rec["action_cmd"])[:, -1]
    T, t, out = len(grip), 1, []
    while t <= T:
        hit = np.flatnonzero(c["pair_hold"][t - 1:])
        if not len(hit):
            break
        t0 = t + int(hit[0])
        u = release_step(c["hand"], t0)
        end = u if u is not None else T + 1
        if not c["hold"][t0 - 1:end - 1].any():
            s = {"t0": t0, "u": u, "n": end - t0, "release": None, "open_and_zero": None, "drop": None, "drop_seen_early": False, "touched": None}
            if u is not None:
                s["release"], s["open_and_zero"] = release_kind(grip[max(1, u - RELEASE_BACK) - 1:u])
                s["drop"], s["drop_seen_early"] = drop_after(z, u)
                s["touched"] = touched_before(rec, u)
            s["event"] = target_event(s)
            out.append(s)
        t = end + 1
    return out


def hold_segments(rec):
    """一个回合的全部持物段，按时间排列（步号从 1 数）。event = 目标事件（原定义），event_a = 掉落换成补充甲之后的目标事件。"""
    m = meta_of(rec)
    c = contact_series(rec, m["site"])
    i_obj = m["state_objects"].index(m["object"])
    z = np.asarray(rec["state_obj_pos"])[:, i_obj, 2]
    hand_z = np.asarray(rec["state_eef_pos"])[:, 2]
    q = np.asarray(rec["state_gripper_qpos"])
    width = q[:, 0] - q[:, 1]
    grip = np.asarray(rec["action_cmd"])[:, -1]
    T, t, out = len(grip), 1, []
    while t <= T:
        hit = np.flatnonzero(c["hold"][t - 1:])
        if not len(hit):
            break
        t0 = t + int(hit[0])
        u = release_step(c["hand"], t0)
        n = (u if u is not None else T + 1) - t0                    # 持物段的步数
        s = {"t0": t0, "u": u, "n": n, "width": float(np.median(width[t0:t0 + WIDTH_STEPS])) if n >= WIDTH_STEPS else None,
             "release": None, "open_and_zero": None, "drop": None, "drop_seen_early": False, "touched": None, "lead": None}
        if u is not None:
            s["release"], s["open_and_zero"] = release_kind(grip[max(1, u - RELEASE_BACK) - 1:u])
            s["drop"], s["drop_seen_early"] = drop_after(z, u)
            s["touched"] = touched_before(rec, u)
            s["lead"] = u - t0 - WIDTH_STEPS                        # 第 5 步执行后报警，到脱手步之前还剩的完整步数
        s["event"] = target_event(s)
        s["event_a"] = s["event"]                                   # 补充甲：只有全合脱手的掉落换算法
        if s["release"] == "close":
            s.update(drop_from_peak(z, hand_z, t0, u))
            s["event_a"] = s["drop_a"]
        out.append(s)
        if u is None:
            break
        t = u + 1
    return out


def target_event(s):
    """目标事件（全合脱手并掉落）：True / False / None（未知）。"""
    if s["u"] is None:
        return None
    return False if s["release"] != "close" else s["drop"]


def settled(rec):
    """放稳(t)，t = 1 … T（下标 t−1）：1 放稳、0 没有、−1 未知（后面不足 10 步）。"""
    m = meta_of(rec)
    c = contact_series(rec, m["site"])
    ok = np.asarray(rec["pred"], bool) & ~c["hand"] & c["support"]
    d = rel_pos(rec, m)
    T = len(ok)
    out = np.full(T, -1, int)
    for t in range(1, T - AFTER + 1):
        out[t - 1] = bool(ok[t - 1:t + AFTER].all()) and np.linalg.norm(d[t:t + AFTER + 1] - d[t], axis=1).max() < STILL
    return out


def rel_pos(rec, m):
    """d_k = s_k 里碗的位置 − 目标标记点的位置，k = 0 … T。"""
    return (np.asarray(rec["state_obj_pos"])[:, m["state_objects"].index(m["object"])]
            - np.asarray(rec["state_site_pos"])[:, m["state_sites"].index(m["site"])])


def settle_summary(rec):
    """首次成立（τ）之后的放稳情况；没有 τ 的回合返回 None。各项 True / False / None（未知）：
      at_tau          τ 当步已放稳
      by_main         主指标：τ 到 τ+40 之间曾经放稳
      at_main         τ+40 时仍稳（放稳(τ+40) 成立，看 τ+40 到 τ+50）；中途失稳、后来又放稳的也算
      first           第一个放稳的步（到 τ+50 为止；没有为 None）
      curve           [51]：到 τ+x 为止是否曾经放稳（1 / 0 / −1 未知），x = 0 … 50
      lost            后续失稳：first 之后到 τ+49（不含 τ+50），谓词、无手、支撑、相对 first 的位移 < 1 毫米有任何一条不再满足 → True / False；
                      "unseen" = 看不到：first 晚于 τ+38 时，到 τ+49 为止都已被"放稳"本身保证（或者记录不够长、已有的步里没有失稳），
                      不进分母；没有放稳过为 None
      lost_step、lost_why   后续失稳时第一次不满足的步，以及那一步不满足的是哪几条（CAUSES 的键）
      resettled       τ+40 时仍稳，但在 first 与 τ+40 之间失稳过"""
    m = meta_of(rec)
    tau = m["tau"]
    if tau is None:
        return None
    s = settled(rec)
    at = lambda t: int(s[t - 1]) if t <= len(s) else -1
    curve, seen, unknown = [], False, False
    first = None
    for x in range(LAST_LABEL + 1):
        v = at(tau + x)
        if v == 1 and not seen:
            seen, first = True, tau + x
        unknown |= v == -1
        curve.append(1 if seen else -1 if unknown else 0)
    tri = lambda v: None if v == -1 else bool(v)
    lost, lost_step, lost_why = None, None, None
    if first is not None:
        c = contact_series(rec, m["site"])
        d = rel_pos(rec, m)
        T, end = len(c["hand"]), tau + LAST_LABEL - 1               # 看到 τ+49
        ks = np.arange(first, min(end, T) + 1)
        broken = {"pred": ~np.asarray(rec["pred"], bool)[ks - 1], "hand": c["hand"][ks - 1], "support": ~c["support"][ks - 1],
                  "shift": np.linalg.norm(d[ks] - d[first], axis=1) >= STILL}
        hit = np.flatnonzero(np.any(list(broken.values()), axis=0))
        if len(hit):
            lost, lost_step, lost_why = True, int(ks[hit[0]]), [x for x, v in broken.items() if v[hit[0]]]
        else:
            lost = UNSEEN if first + AFTER >= end or T < end else False
    at_main = tri(at(tau + MAIN_WINDOW))
    return {"tau": tau, "at_tau": tri(at(tau)), "by_main": tri(curve[MAIN_WINDOW]), "at_main": at_main,
            "first": first, "curve": curve, "lost": lost, "lost_step": lost_step, "lost_why": lost_why,
            "resettled": at_main is True and lost is True and lost_step < tau + MAIN_WINDOW}


def hand_at(rec, t):
    """第 t 步里手指或手掌至少一个子步碰着碗。"""
    return bool(contact_series(rec, meta_of(rec)["site"])["hand"][t - 1])


def touch_history(rec, seg):
    """一个脱手的持物段里，碗碰过手以外的什么（审阅定的两种口径，只写先后，不判断是不是碰落）：
      before4   脱手前 4 步（u−4 … u−1，不含脱手步）碰过的刚体名
      whole     整段（t0 … u−1）的归类，TOUCH 之一；段内没碰、脱手步 u 才碰到的归"脱手步才碰到"
      new_at_u  段内碰过，脱手步又碰到段内没有的一类
      first     整段到脱手步里第一次碰到外物，在脱手步之前几步（0 = 就在脱手步；没碰过为 None）"""
    kind, name = SUPPORT[meta_of(rec)["site"]]
    mask, cls, body = np.asarray(rec["contact_mask"]), np.asarray(rec["contact_class"]), np.asarray(rec["contact_bodies"])
    sort = {b: TOUCH[1] if (body if kind == "body" else cls)[b] == name else TOUCH[2] if cls[b] == "table" else TOUCH[3]
            for b in range(len(body)) if cls[b] not in HANDS}
    hit = lambda k: {b for b in sort if mask[k - 1, b]}
    t0, u = seg["t0"], seg["u"]
    inside, at_u = {sort[b] for k in range(t0, u) for b in hit(k)}, {sort[b] for b in hit(u)}
    whole = (TOUCH[4] if len(inside) > 1 else next(iter(inside))) if inside else TOUCH[5] if at_u else TOUCH[0]
    return {"before4": sorted({str(body[b]) for k in range(max(1, u - RELEASE_BACK), u) for b in hit(k)}), "whole": whole,
            "new_at_u": bool(inside and at_u - inside), "first": next((u - k for k in range(t0, u + 1) if hit(k)), None)}


def label_episode(rec):
    """一个回合的全部标签（写进 labels 的 json 的就是这些字段）。"""
    tau = meta_of(rec)["tau"]
    return {"tau": tau, "T": len(rec["pred"]), "segments": hold_segments(rec), "one_sided": one_sided_segments(rec), "settle": settle_summary(rec),
            "hand_at_tau": None if tau is None else hand_at(rec, tau)}


def alarm_counts(segs, width_thr, key="event"):
    """（key = "event_a" 时按补充甲。）拿起开度 > width_thr（米）就报警（持物段第 5 步执行后）。打不了分的短段不会报警：是目标事件时算漏报。未知的另计，不进误报的分母。"""
    fire = [s["width"] is not None and s["width"] > width_thr for s in segs]
    ev = [i for i, s in enumerate(segs) if s[key] is True]
    no = [i for i, s in enumerate(segs) if s[key] is False]
    return {"events": len(ev), "hit": sum(fire[i] for i in ev), "missed": sum(not fire[i] for i in ev),
            "missed_short": sum(segs[i]["width"] is None for i in ev), "leads": sorted(segs[i]["lead"] for i in ev if fire[i]),
            "known_not": len(no), "known_not_short": sum(segs[i]["width"] is None for i in no), "false_alarms": sum(fire[i] for i in no),
            "unknown": len(segs) - len(ev) - len(no)}


def auc(segs, key="event"):
    """拿起开度对目标事件的 AUC（同分算一半），只算能打分且结局已知的段；某一类为空时 None。"""
    p = np.array([s["width"] for s in segs if s[key] is True and s["width"] is not None])
    q = np.array([s["width"] for s in segs if s[key] is False and s["width"] is not None])
    if not len(p) or not len(q):
        return None
    d = p[:, None] - q[None]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def in_box(obj_pos, site_pos, site_mat, size):
    """LIBERO 的 In（区域类目标）另算一遍：世界系半长 = |site_mat @ size|，下界的 z 再放宽 1 厘米，严格不等。逐步向量化。"""
    half = np.abs(np.einsum("tij,j->ti", np.asarray(site_mat, float), np.asarray(size, float)))
    lo, hi = np.asarray(site_pos) - half, np.asarray(site_pos) + half
    lo[:, 2] -= 0.01
    return np.all((obj_pos > lo) & (obj_pos < hi), axis=1)


if __name__ == "__main__":
    assert popcount(np.array([0, 1, 2 ** 25 - 1], np.uint32)).tolist() == [0, 1, 25]
    assert release_kind([1, 0, 1]) == ("zero", False) and release_kind([1, 0, -1]) == ("open", True) and release_kind([1, 1]) == ("close", False)
    print("标签模块自检通过（手算的例子见 tests/test_place_labels.py）")
