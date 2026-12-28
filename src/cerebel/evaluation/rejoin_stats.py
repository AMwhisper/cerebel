"""接回去（M）的核对、数法、三关、预测、报表（设计见 docs/gen2/rejoin.md 第 5～8 节和登记）。只用 numpy，离线读逐步记录，不载入中间层；只有 feeds 要用 torch 拼五样，叫到的时候才载入。

和跑批那边分开写的，都不从 rejoin_design 取：
registered  该跑哪些：规模从设计原文读，停点从旧记录自己的 meta 读
row         一个编号五支（接回去、顺着、拉回、不停、没停过）各数一份；封的编号（放手、合爪）只看拉回、不停两支，从原始记录现算，和登记的比
two_ended   前两关的区间：没有那件事、掉过的，算下端点当负无穷，算上端点当正无穷，都照样进中位；不丢重抽，碰到无穷结果就是无穷
无穷在 JSON 和报表里都写成"正无穷""负无穷"（登记 h），见 tame、shown
"""
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import blur_stats as bt
from cerebel.evaluation import coast_stats as ct
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pause_stats as pt
from cerebel.evaluation import redirect_stats as rs

DOC, IDS = Path(__file__).resolve().parents[3] / "docs/gen2/rejoin.md", Path(__file__).with_name("rejoin_ids.json")
BACK, FRESH, PULL, FREE, NEVER = "接回去", "顺着", "拉回", "不停", "没停过"
OLD = {FRESH: "runs/gen2_coast/one", PULL: "runs/gen2_pause/bcd", FREE: "runs/gen2_pause/bcd", NEVER: "runs/gen2_pause/a"}
LETTER = {FRESH: "C", PULL: "C", FREE: "D", NEVER: "A"}
FOUR, ALL = (BACK, FRESH, PULL, FREE), range(11)
SCALE = {}                                                          # 缩小的假批次才用：{设计里的个数: 缩小以后几个}
HOLD, CHUNK, MOST = 80, 8, 300                                      # 停几步；一口几步；最多几个任务步
LEVEL, EIGHT, SIXTEEN = 3.0, 8, 16                                  # 停以前最后一步水平走了几毫米以上才封；看继续以后第几步
LINE = {"put": 2.73, "grab": 4.07}                                  # 前两关的线，毫米，写死
EVENT = {"put": ("放手", ct.CARRY, -1, "没张过爪"), "grab": ("合爪", ct.REACH, 1, "没合过爪")}      # 叫什么，停在哪个阶段，爪子命令的正负，没有那件事叫什么
DROPPED, EARLY = "掉过", "还没到停点就结束了"
EXPECT = {"put": 192, "grab": 171, "put clusters": 164, "grab clusters": 145, "put dropped": 6, "moving": 735, "sixteen": 685}      # 从旧记录算应当正好几个
GROUPS = ((0, 8), (8, 16), (16, 24), (24, 10 ** 9))                 # 封的放手，按"不停"再过几步张爪
FED = ("objects", "sites", "fixture", "proprio", "instruction")
FULL = (*(f"fed_{k}" for k in FED), "fed_action")
SKIP = ("git_commit", "batch", "seconds", "pid")
name = ct.name


def firsts(t):
    """第一口该有几步：停点以后还剩几个任务步，最多一口。"""
    return min(CHUNK, MOST - t)


# ======================================================================
# 该跑哪些
# ======================================================================
def registered(text=None):
    """→ [{path, batch, file, swap, instr, episode, 顺着、拉回、不停、没停过各自的旧记录}]。"""
    text = text or DOC.read_text()
    n = lambda s: int(s.replace(",", ""))
    many, each = map(n, re.search(r"L 的 ([\d,]+) 个停点（11 条各 (\d+)）", text).groups())
    off, few = map(n, re.search(r"不换第一口的 (\d+) 局（每条前 (\d+) 个）", text).groups())
    if (many, off) != (11 * each, 11 * few):
        raise ValueError("设计里的局数对不上")
    return [one(b, k, e) for b, m in (("off", few), ("one", each)) for k in ALL for e in range(SCALE.get(m, m))]


def one(batch, k, e):
    tail = f"i{k:02d}_ep{e:03d}.npz"
    return {"path": f"{batch}/steps/C_{tail}", "batch": batch, "file": f"steps/C_{tail}", "swap": batch == "one", "instr": k, "episode": e, **{w: f"{OLD[w]}/steps/{LETTER[w]}_{tail}" for w in OLD}}


def by_id(lines):
    out = {}
    for x in lines:
        out.setdefault((x["instr"], x["episode"]), []).append(x)
    return list(out.values())


# ======================================================================
# 核对：每条问题 = (哪一条, 说明)，说明里不带数值
# ======================================================================
RULES = ("长度", "继续以前和 L 逐位相同", "第一口的命令", "第一口喂的", "别的采样喂的", "随机流", "真的历史、当前状态", "整局和 L 逐位相同", "停法", "非有限数", "采样", "自己前后")


def first_chunk(rec, free, t):
    """接回去的第一口和"不停"那支逐位相同：该有的前几步，策略给的、实际发的都比；另存的整口也拿共同的前几步比。"""
    r, k, bad = t + HOLD, firsts(t), []
    no = lambda what: bad.append(("第一口的命令", what))
    if len(rec["action_cmd"]) < r + k or len(free["action_cmd"]) < t + k:
        return [("第一口的命令", "不够长")]
    for key in ("action_policy", "action_cmd"):
        if not hs.same(rec[key][r: r + k], free[key][t: t + k]):
            no(f"{key} 和不停的不同")
    if not hs.same(free["action_cmd"][t: t + k], free["action_policy"][t: t + k].astype(np.float64)):
        no("不停那支发的不是策略给的")
    whole = rec.get("fed_action")
    if whole is None or whole.shape != (CHUNK, 7) or not hs.same(whole[:k], free["action_policy"][t: t + k]):
        no("模型给的整口和不停的不同")
    if k < CHUNK and not (len(rec["action_cmd"]) == r + k and len(free["action_cmd"]) == t + k and rec["meta"]["finish"] == free["meta"]["finish"] == "timeout"):
        no("短的那局的长度，或者不是走满才结束")
    return bad


def feeds(rec, t, swap, vec, names, cfg):
    """每一次采样真正喂给模型的五样，从记录里的真状态另拼，先转成正式的格式再比字节和摘要 → ([(哪一条, 说明)], {各比了几次, 那两帧和停末比哪几样不同})。
    换的那一次用第 t − 1、t 步做完的两帧，别的用当时最近的两帧。"""
    from cerebel.obs.libero_goal import build_obs, stack_states, token_obs
    frame = lambda i: {k: rec[f"state_{k}"][max(i, 0)] for k in rs.FRAMES}
    made = lambda i: {k: v.numpy() for k, v in token_obs(build_obs(stack_states([frame(i - 1), frame(i)])), vec, names, cfg).items()}
    F, r, bad, n = rec["meta"]["feeds"], t + HOLD, [], Counter()
    want = [i for i, y in enumerate(F) if y["step"] == r + 1] if swap else []
    if [i for i, y in enumerate(F) if y["lent"]] != want or swap and len(want) != 1:
        bad.append(("第一口喂的", "换没换、换的是哪一次"))
    if [k in rec for k in FULL] != [swap] * len(FULL):
        bad.append(("第一口喂的", "另存的六样"))
    for i, y in enumerate(F):
        first = i in want
        x, rule = made(t if first else y["step"] - 1), "第一口喂的" if first else "别的采样喂的"
        bad += [(rule, k) for k in FED if y[k] != rs.digest(x[k])]
        n[rule] += 1
        if first:
            end = made(r)
            bad += [(rule, f"另存的 {k}") for k in FED if f"fed_{k}" not in rec or not hs.same(rec[f"fed_{k}"], x[k])]
            n.update({f"和停末不同 {k}": x[k].tobytes() != end[k].tobytes() for k in FED})
            if x["proprio"].tobytes() == end["proprio"].tobytes():
                bad.append((rule, "手那一项和停末的一样，看不出换没换"))
    return bad, n


def truth(rec):
    """叫模型以前、以后，真的历史和当前状态都没有被改写：四个摘要都和从记录另算的相同。采样以前记的那一次也比。"""
    now = lambda s: rs.digest(*(rec[f"state_{k}"][s - 1] for k in rs.FRAMES))
    bad = [("真的历史、当前状态", "采样以前")] * any(y["hist"] != rs.history_digest(rec, y["step"]) for y in rec["meta"]["samples"])
    for y in rec["meta"]["feeds"]:
        h, c = rs.history_digest(rec, y["step"]), now(y["step"])
        bad += [("真的历史、当前状态", w) for w, a, b in (("叫模型以前", "hist", "now"), ("叫模型以后", "hist after", "now after")) if (y[a], y[b]) != (h, c)]
    return sorted(set(bad))


def whole(rec, old):
    """不换第一口的：除了多记的 feeds，整局和 L 逐位相同；meta 另除掉提交号、批次名、用时、进程号，别的不放宽。"""
    a, b = rec["meta"], old["meta"]
    bad = [k for k in sorted({*rec, *old} - {"meta"}) if k not in rec or k not in old or not hs.same(rec[k], old[k])] + ["旧记录里不该有 feeds"] * ("feeds" in b)
    return [("整局和 L 逐位相同", y) for y in bad + [f"meta 的 {k}" for k in sorted({*a, *b} - {*SKIP, "feeds"}) if k not in a or k not in b or a[k] != b[k]]]


COUNTS = {"继续以前": "到继续为止，和 L 逐位比（局）", "第一口": "第一口的命令，和不停逐位比（局）", "第一口的步": "第一口的命令（步）", "第一口喂的": "第一口喂的五样，从停点那两帧另拼（局）", "别的采样喂的": "别的采样喂的五样，从真的历史另拼（次采样）", "随机流": "随机流，同一次采样的摘要和任务步号（局）", "历史": "叫模型以前、以后，真的历史和当前状态（次采样）",
          "整局": "不换第一口的，整局和 L 逐位比（局）", "停法": "滑几步、锁在哪、停着的命令，照记录另推（局）", "坏数": "非有限数（局）", "自己": "一局自己前后对得上（局）", "旧": "旧记录是不是该配的那一局（局）", "逐局": "另写的脚本，逐局比（局）"}


def check(rec, old, free, x):
    """一局的全部核对，喂的五样除外 → {n：核了多少, bad}。old：L 的顺着；free：不停，不换第一口的用不到。遇到不过的接着核完，只有长度不对的没法往下核。"""
    t, m, s = old["meta"]["t"], rec["meta"], rec["meta"]["samples"]
    r = t + HOLD
    n, bad = Counter(), [("长度", y) for y in bt.lengths(rec)] or [("长度", "没有停满，或者继续以后一步都没走")] * (len(rec["action_cmd"]) <= r)
    if bad:
        return {"n": n, "bad": bad}
    # 停法：顺着滑照旧开着，和从记录另推的、和 L 的都一样
    y = ct.stop_one(rec, t)
    bad += [("停法", w) for _, w in ct.marks(m.get("coast", []), y["stops"]) + ct.commands(rec, y["stops"])] + [("停法", "喊停、锁住、继续的步号和 L 不同")] * (m.get("coast") != old["meta"].get("coast"))
    n["停法"] += 1
    # 到继续为止：每一列，采样以前记的真历史、随机流含继续以后的第一次
    early = lambda a: [z for z in a if z["step"] <= r + 1]
    bad += [("继续以前和 L 逐位相同", w) for w in pt.prefix(rec, old, r)]
    if early(s) != early(old["meta"]["samples"]) or not early(s) or (early(s)[-1]["step"], early(s)[-1]["task"]) != (r + 1, t + 1):
        bad.append(("继续以前和 L 逐位相同", "采样的摘要，含继续以后的第一次"))
    n["继续以前"] += 1
    a, b = bt.noise_of(rec), bt.noise_of(old)
    j = min(len(a), len(b))
    bad += [] if j and a[:j] == b[:j] else [("随机流", "和 L 都有的那一段")]
    if x["swap"]:
        bad += first_chunk(rec, free, t)
        n.update({"第一口": 1, "第一口的步": firsts(t)})
        z = [q for q in free["meta"]["samples"] if q["step"] == t + 1]
        if len(z) != 1 or z[0]["task"] != t + 1 or not early(s) or z[0]["noise"] != early(s)[-1]["noise"]:
            bad.append(("随机流", "继续以后第一次采样，和不停在停点重算的那一次"))
    else:
        bad += whole(rec, old)
        n["整局"] += 1
    n["随机流"] += 1
    bad += truth(rec)
    n["历史"] += len(m["feeds"])
    if [z["step"] for z in m["feeds"]] != [z["step"] for z in s]:
        bad.append(("采样", "叫模型的步和采样的步对不上"))
    bad += [("非有限数", w) for w in bt.finite(rec, y["held"])]
    n["坏数"] += 1
    bad += [({"滑几步、锁在哪": "停法", "真的历史": "真的历史、当前状态"}.get(rule, rule), w) for rule, w in ct.alone(rec, y, True)]
    n["自己"] += 1
    return {"n": n, "bad": bad}


def owed(lines):
    """只看清单该核几局。采样、步数要看记录和停点，另数。"""
    N, on = len(lines), sum(x["swap"] for x in lines)
    return Counter({**dict.fromkeys(("停法", "继续以前", "随机流", "坏数", "自己"), N), "第一口": on, "第一口喂的": on, "整局": N - on, "旧": len({x[w] for x in lines for w in OLD if x["swap"] or w == FRESH}), "逐局": 5 * on})


def matched(rec, role, x, pull=None):
    """旧记录是不是该配的那一局，照它该当什么用来核；停点以前和拉回逐位相同 → 不对的。"""
    m, k, e = rec["meta"], x["instr"], x["episode"]
    want = {"arm": LETTER[role], "instr": k, "episode": e, "seed": 98000 + 100 * k + e, "start": e % ad.STARTS, "file": f"steps/{LETTER[role]}_i{k:02d}_ep{e:03d}.npz", "git_dirty": False}
    bad = [f"{y} 不对" for y, v in want.items() if m.get(y) != v] + ["有没有停点"] * ((m.get("t") is None) != (role == NEVER)) + ["有没有顺着停的账"] * (("coast" in m) != (role == FRESH))
    if pull is not None:
        t = pull["meta"]["t"]
        bad += ["停点不同"] * (role != NEVER and m.get("t") != t) + ["停点以前和拉回不同"] * bool(pt.prefix(rec, pull, t))
    return bad


# ======================================================================
# 一支一份
# ======================================================================
def arm(rec, t, ph, base):
    """一支：做没做成；停点（继续）以后第 8、16 个任务步离停点多远；那件事发生以前在哪、再过几步、掉没掉。base：从第几行起算继续以后，停过的是 t + 80，没停的是 t。"""
    m, P, c = rec["meta"], rec["state_eef_pos"], rec["action_cmd"][:, 6]
    T = len(c)
    go = lambda i: (P[base + i] - P[t]).tolist() if base + i <= T else None
    out = {"success": bool((rec["own"] == 1).any()), "left": T - base, "finish": m["finish"], "go": go(EIGHT), "go16": go(SIXTEEN), "spot": None, "wait": None, "drop": None, "why": None}
    what = next((w for w, v in EVENT.items() if v[1] == ph), None)
    if what is None or T < base:                                    # 还没到停点就结束的，只有配错了编号才会有
        return dict(out, why=what and EARLY)
    _, _, sign, none = EVENT[what]
    thing = rec["state_obj_pos"][:, m["state_objects"].index(ct.THING[m["instr"]])]
    j = next((i for i in range(base, T) if c[i] * sign > 0), None)
    if j is not None:
        out |= {"spot": (thing if what == "put" else P)[j, :2].tolist(), "wait": j - base}
    if what == "put":
        apart = thing - P
        out["drop"] = bool((np.linalg.norm(apart[t: (T if j is None else j) + 1] - apart[t], axis=1) > ct.DROP).any())
    out["why"] = "，也".join(w for w, yes in ((none, j is None), (DROPPED, bool(out["drop"]))) if yes) or None
    return out


def row(k, e, new, old):
    """一个编号。new：接回去的记录；old：{顺着、拉回、不停、没停过: 记录}。"""
    C = old[PULL]
    t, P = C["meta"]["t"], C["state_eef_pos"]
    v, ph = P[t] - P[t - 1], ct.phase(C, t)
    arms = {w: arm(rec, t, ph, t + HOLD if w in (BACK, FRESH, PULL) else t) for w, rec in ((BACK, new), *((w, old[w]) for w in (FRESH, PULL, FREE, NEVER)))}
    level, size = 1000 * float(np.hypot(*v[:2])), float(np.hypot(*v[:2]))
    u = v[:2] / size if size else np.zeros(2)
    left = np.array([-u[1], u[0]])                                  # 从上往下看，逆时针转 90 度
    what = next((w for w, q in EVENT.items() if q[1] == ph), None)
    for x in arms.values():                                         # 都和"不停"比，毫米
        d = None if what is None or x["why"] or arms[FREE]["why"] else 1000 * np.subtract(x["spot"], arms[FREE]["spot"])
        x |= {"short": None if d is None else float(d @ u), "side": None if d is None else float(d @ left), "far": None if d is None else float(np.hypot(*d))}
    both = [arms[w] for w in (PULL, FREE)]
    out = "别的阶段" if what is None else "走不到 3 毫米" if not level >= LEVEL else "有一支没有那件事" if any(x["spot"] is None for x in both) else "有一支掉过" if any(x["drop"] for x in both) else "封的"
    return {"instr": k, "episode": e, "start": e % ad.STARTS, "t": t, "phase": ph, "what": what, "v": v.tolist(), "level": level, "out": out, "sealed": out == "封的", "moving": bool(np.linalg.norm(v) >= ct.FAST and arms[PULL]["go"] and arms[FREE]["go"]), "touch": k == ct.PUSH and t in ct.pads(C), "arms": arms}


ARM_NAMES = ("做没做成", "继续以后走了几步", "为什么结束", "第 8 步在哪", "第 16 步在哪", "那件事以前在哪", "再过几步", "掉没掉", "为什么用不上", "短了多少", "横着偏多少", "离不停多远")
ROW_NAMES = ("停点", "阶段", "停以前最后一步", "水平走了多少", "封没封，为什么", "是不是那 735 个", "停点那一步碰着盘子")


def steps_of(rows):
    """逐局的每一项，另写的脚本要一个一个对上。"""
    return {f"{w} #{r['instr']} {r['episode']}": [x[k] for k in ("success", "left", "finish", "go", "go16", "spot", "wait", "drop", "why", "short", "side", "far")] for r in rows for w, x in r["arms"].items()}, {f"#{r['instr']} {r['episode']}": [r[k] for k in ("t", "phase", "v", "level", "out", "moving", "touch")] for r in rows}


# ======================================================================
# 区间
# ======================================================================
def draws(items, pick):
    """每次重抽的中位 → [抽了几次]。items：[(指令, 起点, 数)]，数可以是无穷。同一个（指令、起点）的一起抽，抽到几次算几次，偶数取中间两个的平均；一对都没抽到的记 NaN，由调用方数。"""
    items = sorted(items, key=lambda z: z[2])
    v = np.array([z[2] for z in items], float)
    many = {k: ct.times(pick, k) for k in {z[0] for z in items}}
    w = np.cumsum(np.stack([many[k][:, s] for k, s, _ in items], 1), 1)
    total = w[:, -1]
    at = lambda j: v[np.argmax(w >= j[:, None], 1)]
    return np.where(total > 0, (at((total + 1) // 2) + at(total // 2 + 1)) / 2, np.nan)


def point(v, p):
    """排好序，第 p × (个数 − 1) 个（从 0 数），线性插值，和 np.quantile 一样；有正权的那一端是无穷，结果就是无穷。"""
    v = np.sort(v)
    a = p * (len(v) - 1)
    i, w = int(a), a - int(a)
    if w == 0 or np.isinf(v[i]):
        return float(v[i])
    return float(v[i + 1]) if np.isinf(v[i + 1]) else float(v[i] + w * (v[i + 1] - v[i]))


def two_ended(items, pick):
    """前两关的规矩：数是 None 的，算下端点当负无穷，算上端点当正无穷 → {all, n 可比的, worst 当最差的, starts 几簇, mid 可比的中位, ci, empty 一对都没抽到的几次}。"""
    use = [v for *_, v in items if v is not None]
    out = {"all": len(items), "n": len(use), "worst": len(items) - len(use), "starts": len({(k, s) for k, s, _ in items}), "mid": float(np.median(use)) if use else None, "ci": None, "empty": 0}
    if not items:
        return out
    low, high = (draws([(k, s, worst if v is None else v) for k, s, v in items], pick) for worst in (-np.inf, np.inf))
    out["empty"] = int(np.isnan(low).sum())
    return out if out["empty"] else dict(out, ci=[point(low, 0.025), point(high, 0.975)])


def middle(items, pick):
    """只描述的：只算可比的。有的重抽一对都没抽到，就不报区间，报有几次。"""
    return two_ended([z for z in items if z[2] is not None], pick)


inside = lambda ci, line: ci is not None and bool(ci[0] > -line and ci[1] < line)      # 正好碰线、碰到无穷都算没过


# ======================================================================
# 报表里的数
# ======================================================================
half = lambda v: float(np.median(v)) if len(v) else None
usable = lambda x: x["why"] is None


def place(rows, what, pick):
    """放手，或者合爪：封好的那些编号上，各支和"不停"比。"""
    S, line = [r for r in rows if r["what"] == what and r["sealed"]], LINE[what]
    each = lambda f: [(r["instr"], r["start"], f(r["arms"])) for r in S]
    of = lambda w, key: each(lambda a: a[w][key])
    arms = {w: {"short": two_ended(of(w, "short"), pick), "side": middle(of(w, "side"), pick), "side size": half([abs(r["arms"][w]["side"]) for r in S if usable(r["arms"][w])]), "far": middle(of(w, "far"), pick), "why": dict(sorted(Counter(r["arms"][w]["why"] for r in S if not usable(r["arms"][w])).items()))} for w in (BACK, FRESH, PULL, NEVER)}
    near = two_ended(each(lambda a: a[PULL]["far"] - a[BACK]["far"] if usable(a[BACK]) else None), pick)
    B = [r["arms"] for r in S if usable(r["arms"][BACK])]           # 比离多远，两边用同一批编号
    both, passed = [half([a[w]["far"] for a in B]) for w in (BACK, PULL)], inside(arms[BACK]["short"]["ci"], line)
    gain = middle(each(lambda a: a[BACK]["short"] - a[FRESH]["short"] if usable(a[BACK]) and usable(a[FRESH]) else None), pick)
    lack = Counter((usable(r["arms"][BACK]), usable(r["arms"][FRESH])) for r in S)
    count = Counter(r["out"] for r in rows if r["what"] == what)
    out = {"n": len(S), "starts": len({(r["instr"], r["start"]) for r in S}), "count": {k: count[k] for k in ("封的", "走不到 3 毫米", "有一支没有那件事", "有一支掉过")}, "arms": arms, "passed": passed, "near": near,
           "same": {BACK: both[0], PULL: both[1], "n": len(B), "farther": bool(passed and both[0] > both[1])}, "each": {"in line": sum(abs(a[BACK]["short"]) < line for a in B), "but farther": sum(abs(a[BACK]["short"]) < line and a[BACK]["far"] > a[PULL]["far"] for a in B)},
           "gain": gain, "lack": {"可比的": lack[True, True], "两边都缺": lack[False, False], f"只缺{BACK}": lack[False, True], f"只缺{FRESH}": lack[True, False]}}
    if what == "put":
        out["groups"] = {}
        for a, b in GROUPS:
            g = [r["arms"] for r in S if a <= r["arms"][FREE]["wait"] < b]
            out["groups"][f"{a}～{b - 1}" if b < 10 ** 9 else f"{a} 以上"] = {"n": len(g), **{w: {"n": sum(usable(x[w]) for x in g), "mid": half([x[w]["short"] for x in g if usable(x[w])])} for w in (BACK, FRESH, PULL)}}
    return out


def report(rows):
    pick = ct.picks()
    P = {w: place(rows, w, pick) for w in EVENT}
    D = {f"{BACK} − {w}": ct.gap(rows, {f"#{k}": (k, BACK, w) for k in ALL}, pick) for w in (PULL, FREE, FRESH)}
    ok = {"一": P["put"]["passed"], "二": P["grab"]["passed"], "三": Fraction(*D[f"{BACK} − {PULL}"]["low"]) > 0}
    won = lambda g: {w: sum(r["arms"][w]["success"] for r in g) for w in FOUR}
    S = {f"#{k}": {"n": sum(r["instr"] == k for r in rows), **won([r for r in rows if r["instr"] == k])} for k in ALL}
    S |= {"全部": {"n": len(rows), **won(rows)}} | {ph: {"n": sum(r["phase"] == ph for r in rows), **won([r for r in rows if r["phase"] == ph])} for ph in (ct.REACH, ct.CARRY, ct.REST)}
    push, carry = [r for r in rows if r["instr"] == ct.PUSH], [r for r in rows if r["phase"] == ct.CARRY]
    S |= {"推盘子，停点那一步碰着盘子": {"n": sum(r["touch"] for r in push), **won([r for r in push if r["touch"]])}}
    drop = {"n": len(carry), **{w: sum(r["arms"][w]["drop"] for r in carry) for w in FOUR}}
    # 头 8 步补回几成，用 L 那 735 个
    move = [r for r in rows if r["moving"]]
    as_l = [dict(r, arms={ct.FRESH: r["arms"][BACK], ct.PULL: r["arms"][PULL], ct.FREE: r["arms"][FREE]}) for r in move]
    back = ct.regained(as_l, pick) if all(r["arms"][BACK]["go"] for r in move) else None
    # 第 8、16 步离"不停"多远：先封三支都够 16 步的，再取接回去也够的
    three = [r for r in move if all(r["arms"][w]["go16"] for w in (FRESH, PULL, FREE))]
    four = [r["arms"] for r in three if r["arms"][BACK]["go16"]]
    off = lambda w, key: float(np.mean([1000 * np.linalg.norm(np.subtract(a[w][key], a[FREE][key])) for a in four])) if four else None
    late = {"sealed": len(three), "n": len(four), "short": dict(sorted(Counter(r["arms"][BACK]["finish"] for r in three if not r["arms"][BACK]["go16"]).items())), "8": {w: off(w, "go") for w in (BACK, FRESH, PULL)}, "16": {w: off(w, "go16") for w in (BACK, FRESH, PULL)}}
    return {"places": P, "pairs": D, "ok": ok, "passed": all(ok.values()), "won": S, "drop": drop, "back": back, "late": late, "count": dict(sorted(Counter(r["out"] for r in rows).items()))}


# ======================================================================
# 预测、读法、摊平
# ======================================================================
within = lambda v, a, b: Fraction(a) <= Fraction(v) <= Fraction(b)
CANNOT = "不可判"


def predictions(R):
    """按点估计、不舍入判，区间含两端；几件事连着写的都对才算成立。一对可比的都没有，写不可判。"""
    P, ok = R["places"], R["ok"]
    put, grab = P["put"]["arms"][BACK]["short"]["mid"], P["grab"]["arms"][BACK]["short"]["mid"]
    pull, free = (100 * Fraction(*R["pairs"][f"{BACK} − {w}"]["exact"]) for w in (PULL, FREE))
    back, late = R["back"] and R["back"]["ratio"], R["late"]["16"][BACK]
    say = lambda v, a, b, more=True: CANNOT if v is None else "成立" if more and within(v, a, b) else "不成立"
    num, gate = lambda v, f="+.2f": "—" if v is None else format(float(v), f), lambda i: f"第{i}关{'过' if ok[i] else '没过'}"
    mm, pc = lambda v: f"{num(v)} 毫米", "—" if back is None else f"{100 * back:.1f}%"
    return [["Claude 1", "第一关过，放手 −1.5～+0.5 毫米", f"{mm(put)}，{gate('一')}", say(put, "-3/2", "1/2", ok["一"])], ["Claude 2", "第二关过，合爪 −3.0～0.0 毫米", f"{mm(grab)}，{gate('二')}", say(grab, -3, 0, ok["二"])], ["Claude 3", "第三关没过，+0.3～+2.2 个百分点", f"{num(pull)}，{gate('三')}", say(pull, "3/10", "11/5", not ok["三"])],
            ["Claude 4", "头 8 步补回 90%～115%", pc, say(back, "9/10", "23/20")], ["Claude 5", "接回去 − 不停在 −1.8～+0.4 个百分点之间", num(free), say(free, "-9/5", "2/5")], ["Claude 6", "四支都够 16 步的那批，第 16 步离“不停”平均 5～10 毫米", num(late, ".2f"), say(late, 5, 10)],
            ["Astra 1", "第一关没过，放手 −3.5～+0.5 毫米", f"{mm(put)}，{gate('一')}", say(put, "-7/2", "1/2", not ok["一"])], ["Astra 2", "第二关过，合爪 −2.8～+0.5 毫米", f"{mm(grab)}，{gate('二')}", say(grab, "-14/5", "1/2", ok["二"])], ["Astra 3", "第三关没过，M 减拉回 −0.5～+1.8 个百分点", f"{num(pull)}，{gate('三')}", say(pull, "-1/2", "9/5", not ok["三"])],
            ["Astra 4", "头 8 步补回 88%～112%", pc, say(back, "22/25", "28/25")], ["Astra 5", "M 减不停 −2.6～−0.3 个百分点", num(free), say(free, "-13/5", "-3/10")], ["Astra 6", "四支都够的子集，第 16 步离不停平均 7～13 毫米", num(late, ".2f"), say(late, 7, 13)]]


def reading(R):
    """第 7 节，事先说好怎么读 → [[看到什么, 怎么读]]。放手、合爪、做成分开说。"""
    ok, out = R["ok"], []
    lost = [n for i, n in (("一", "放手"), ("二", "合爪")) if not ok[i]]
    if lost:
        out.append(["第一关或者第二关没过", f"没过的是{'、'.join(lost)}。这套组合没有达到这次的目标，不能读成“代价不在第一口”。停法这条线到此为止"])
    elif not ok["三"]:
        out.append(["前两关过，第三关没过", "偏短缩到了预设的范围里，成败上没有达标。也到此为止，记下来"])
    else:
        out.append(["三关都过", "只说：在这批旧停点上，顺着停加还原第一口，这一套达标了。可以另外起草一个能在线用的办法，要先想好停的时候东西被动过怎么办，另行批准"])
    for i, w in (("一", "put"), ("二", "grab")):
        s = R["places"][w]["same"]
        if s["farther"]:
            out.append([f"第{i}关过了，离“不停”却更远", f"{EVENT[w][0]}短了多少达标，离“不停”多远的中位却比拉回大：{s[BACK]:.2f} 对 {s[PULL]:.2f} 毫米"])
    return out


INF = {np.inf: "正无穷", -np.inf: "负无穷"}


def tame(x):
    """可以写进 JSON 的样子：无穷写成两个词；有 NaN 就报错，不许混过去。"""
    if isinstance(x, dict):
        return {str(k): tame(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tame(v) for v in x]
    if isinstance(x, (float, np.floating)):
        if np.isnan(x):
            raise ValueError("报表里出了 NaN")
        return INF.get(float(x), float(x))
    return x.item() if isinstance(x, np.generic) else x


def numbers(R):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    out = {}

    def put(head, v):
        for k, x in v.items():
            if k == "ci":
                out.update({f"{head} lo": x and x[0], f"{head} hi": x and x[1]})
            elif isinstance(x, dict):
                put(f"{head} {k}", x)
            elif k not in ("exact", "instr"):
                out[f"{head} {k}"] = x
    put("M", R)
    return tame(out | {f"预测 {w}": v for w, _, _, v in predictions(R)})


# ======================================================================
# 报表
# ======================================================================
def shown(v, f="+.2f"):
    return "—" if v is None else INF[v] if np.isinf(v) else format(v, f)


def lines(R):
    P, D, S, out = R["places"], R["pairs"], R["won"], []
    span = lambda x, f="+.2f": f"没有区间：{x['empty']} 次重抽一对都没抽到" if x["empty"] else "—" if x["ci"] is None else f"{shown(x['ci'][0], f)}～{shown(x['ci'][1], f)}"
    tick, pct, pspan = ct.tick, ct.pct, ct.span
    v = D[f"{BACK} − {PULL}"]
    s = {w: P[w]["arms"][BACK]["short"] for w in EVENT}
    gates = [[f"**{i}、{EVENT[w][0]}还短不短**", f"接回去 − 不停，{P[w]['n']} 个", f"{shown(s[w]['mid'])}（{span(s[w])}）毫米", f"区间整个在 −{LINE[w]}～+{LINE[w]} 毫米之间", tick(R["ok"][i])] for i, w in (("一", "put"), ("二", "grab"))]
    gates.append(["**三、多做成没有**", "接回去 − 拉回，11 条等权", f"{pct(v['diff'])}（{pspan(v['ci'])}），下界 {float(Fraction(*v['low'])):+.2f} 个百分点", "下界高于 0", tick(R["ok"]["三"])])
    out += ["## 三关", "", "过没过拿没有取整的数判，正好碰线算没过。前一关没过，后面的照样算、照样报，不改往不往下做的结论。没过只说明没达标。", "", *hs.table(["", "量什么", "数", "过线", ""], gates)]
    for w, (event, *_) in EVENT.items():
        A, n, same, each = P[w]["arms"], P[w]["n"], P[w]["same"], P[w]["each"]
        out += [f"## {event}：几支并列，都和“不停”比", "", f"封好的 {n} 个编号，{P[w]['starts']} 个（指令，起点）簇。沿停以前走的方向，负的是短了；横着，往左为正。毫米，中位。没有停过的那支是 F 的 A，照常每 8 步采样一次，只列这一行。", "",
                *hs.table(["", "短了多少", "95% 区间", "可比的 / 当最差的", "为什么", "横着偏多少", "95% 区间", "绝对值", "离“不停”多远", "95% 区间"], [[q, shown(x["short"]["mid"]), span(x["short"]), f"{x['short']['n']} / {x['short']['worst']}", "，".join(f"{y} {c}" for y, c in x["why"].items()) or "—", shown(x["side"]["mid"]), span(x["side"]), shown(x["side size"], ".2f"), shown(x["far"]["mid"], ".2f"), span(x["far"], ".2f")] for q, x in A.items()]),
                f"接回去比拉回近了多少（正的是近了，不当第四关）：{shown(P[w]['near']['mid'])}（{span(P[w]['near'])}）毫米，{P[w]['near']['n']} 个可比，{P[w]['near']['worst']} 个当最差。", "",
                f"同一批 {same['n']} 个编号上，离“不停”多远的中位：接回去 {shown(same[BACK], '.2f')}，拉回 {shown(same[PULL], '.2f')}。" + ("**短了多少达标，离得却更远。**" if same["farther"] else "") + f"逐个看，自己短得在线以内的 {each['in line']} 个，其中离得比拉回那支还远的 {each['but farther']} 个。", ""]
    g, d = {w: P[w]["gain"] for w in EVENT}, D[f"{BACK} − {FRESH}"]
    out += ["## 第一口的增量：接回去和顺着比", "", "同一个编号先相减，再取中位；做成按全部逐对相减，11 条等权取均值。这才是第一口多带来的；和拉回比的是整套。", "",
            *hs.table(["", "接回去 − 顺着", "95% 区间", *P["put"]["lack"]], [[f"{EVENT[w][0]}，沿停以前走的方向（毫米）", shown(g[w]["mid"]), span(g[w]), *P[w]["lack"].values()] for w in EVENT] + [["做成（百分点）", pct(d["diff"]), pspan(d["ci"]), d["n"], 0, 0, 0]])]
    F, H = D[f"{BACK} − {FREE}"], D[f"{BACK} − {FRESH}"]
    out += ["## 做成，四支并列", "", "丢几个、救回几个是接回去对拉回。每条的数只描述，没有做多重比较校正。", "",
            *hs.table(["", "几局", *FOUR, "接回去 − 拉回", "95% 区间", "丢几个", "救回几个", "接回去 − 不停", "95% 区间", "接回去 − 顺着", "95% 区间"], [[n, S[q]["n"], *(S[q][w] for w in FOUR), pct(a["diff"]), pspan(a["ci"]), a["lost"], a["won"], pct(b["diff"]), pspan(b["ci"]), pct(c["diff"]), pspan(c["ci"])] for n, q, a, b, c in [("**11 条等权**", "全部", v, F, H)] + [(name(k), f"#{k}", v["each"][f"#{k}"], F["each"][f"#{k}"], H["each"][f"#{k}"]) for k in ALL]])]
    out += ["## 停在哪个阶段；推盘子；掉了东西的", "", *hs.table(["做成", "几局", *FOUR], [[q, S[q]["n"], *(S[q][w] for w in FOUR)] for q in (ct.REACH, ct.CARRY, ct.REST)] + [[name(ct.PUSH), S[f"#{ct.PUSH}"]["n"], *(S[f"#{ct.PUSH}"][w] for w in FOUR)], ["其中停点那一步夹爪碰着盘子的", S["推盘子，停点那一步碰着盘子"]["n"], *(S["推盘子，停点那一步碰着盘子"][w] for w in FOUR)]]),
            f"掉了东西的，拿着走的时候停的 {R['drop']['n']} 局里：" + "，".join(f"{w} {R['drop'][w]}" for w in FOUR) + "。", ""]
    b, late = R["back"], R["late"]
    out += ["## 头 8 步补回几成；第 8、16 步离“不停”多远", "", "固定用 L 那 735 个。" + (f"补回 **{100 * b['ratio']:.1f}%**（{100 * b['ci'][0]:.1f}%～{100 * b['ci'][1]:.1f}%）。" if b and b["ci"] else "算不了。"), "",
            f"三支都够 16 步的先封 {late['sealed']} 个，接回去也够的 {late['n']} 个，四支都在这一批上比；不够的 {late['sealed'] - late['n']} 个" + ("：" + "，".join(f"{ENDED.get(k, k)} {c}" for k, c in late["short"].items()) if late["short"] else "") + "。手的三维距离，平均，毫米。", "", *hs.table(["", BACK, FRESH, PULL], [[f"第 {i} 步", *(shown(late[i][w], ".2f") for w in (BACK, FRESH, PULL))] for i in ("8", "16")])]
    out += [f"## 封好的 {P['put']['n']} 个放手，按“不停”再过几步张爪分", "", "短了多少的中位（可比的几个），毫米；组里人少，不报区间。", "", *hs.table(["不停再过几步张爪", "几个", BACK, FRESH, PULL], [[q, x["n"], *(f"{shown(x[w]['mid'])}（{x[w]['n']}）" for w in (BACK, FRESH, PULL))] for q, x in P["put"]["groups"].items()])]
    out += ["## 没有用到的局", "", *hs.table(["", "停在这个阶段的", *P["put"]["count"]], [[f"{EVENT[w][0]}（{EVENT[w][1]}）", sum(P[w]["count"].values()), *P[w]["count"].values()] for w in EVENT]), f"停在别的阶段、前两关用不到的 {R['count'].get('别的阶段', 0)} 局，三样加起来是全部 {sum(R['count'].values()):,} 局。封好的里面，接回去当最差的见上面两张表。", ""]
    return out + ["## 预测", "", *hs.table(["", "内容", "数", "判定"], predictions(R)), "## 照第 7 节怎么读", "", *hs.table(["看到什么", "怎么读"], reading(R))]


ENDED = {"done": "做成满 10 步就结束的", "timeout": "走满 300 步的"}


def ids():
    return json.loads(IDS.read_text())


if __name__ == "__main__":
    from cerebel.evaluation import rejoin_synth
    rejoin_synth.main()
