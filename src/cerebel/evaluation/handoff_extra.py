"""小闭环"放碗后换指令"在基线批之后补的报表和核对：**基线后加，只作诊断**，不改主判断
（定义见 docs/gen2/handoff.md"第一段的审阅结论与基线后加的内容"，看到任何正式结果之前写定；只用 numpy，离线读逐步记录）。

报表：row_of 在 handoff_stats.row_of 的一行上加三项，原有的键不动。
  arrived      移位到位没有：移位结束时离起始区域的距离 ≤ 移位开始时用的阈值；没有启动移位为 None
  fail         主口径失败归哪一类（FAILS 的下标 + 1，按顺序归、互斥），成功为 None
  same_time    只对 S 链：最后一步"同一时点几何"成立并且第二段谓词为真。不要求接触，不说明碗已经放稳。D 链为 None
同一时点几何 = 谓词自己读到的几何照 LIBERO 的 site_object.under 算（没有接触那一半）：
  δ = pred_site_mat @ (pred_obj_pos − pred_site_pos)，|δx| < h_x，|δy| < h_y，h_z − 0.005 < δz < h_z + 0.10，h = 炉子 cook_region 的半边长
  谓词 On = 这个几何 且 碗与炉子有接触；谓词看的是这一步最后一个子步算出的接触，所以逐步应有 谓词 = 几何 且 支撑接触（最后一个子步）

核对（读任何成败之前做，只返回比了多少、哪里不同，不碰成败）：
  same_step    同一回合里两支在同一步交接的，整条物理轨迹逐位相同
  noise_prefix 噪声诊断对正式批的十步：到移位结束（动作到第 r + n 步，State 到 s_(r+n)）逐位相同；没交接的比整条
  starts       起点 s_0 的扁平状态与 V2.1 的 P1 同指令、同起点编号的记录逐位相同；D 链连设施位姿
"""
import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import place_labels as pl
from cerebel.evaluation.handoff_design import ARMS, CHAINS, NAMES

COOK = np.array([0.075, 0.075, 0.0025])                             # flat_stove.xml 里 cook_region 的半边长（米）
UNDER_BELOW, UNDER_HEIGHT = 0.005, 0.10                             # site_object.under 的竖直边界
FAILS = ("① 第一段没交接", "② 移位没到位，第二段没报完成", "③ 其余第二段没报完成的", "④ 第二段报了完成，终局第一段谓词为假", "⑤ 其余")
FIXTURES = ("fixture_names", "fixture_pos", "fixture_quat")


# ======================================================================
# 一个回合一行
# ======================================================================
def same_time_geometry(rec):
    """[T] 每一步谓词读到的几何在不在炉子的 cook_region 上（不看接触）。"""
    d = np.einsum("tij,tj->ti", rec["pred_site_mat"], rec["pred_obj_pos"] - rec["pred_site_pos"])
    return (np.abs(d[:, :2]) < COOK[:2]).all(1) & (COOK[2] - UNDER_BELOW < d[:, 2]) & (d[:, 2] < COOK[2] + UNDER_HEIGHT)


def support_last(rec):
    """[T] 每一步最后一个子步碗有没有碰着目标支撑。"""
    kind, name = pl.SUPPORT[rec["meta"]["site"]]
    sel = np.asarray(rec["contact_bodies" if kind == "body" else "contact_class"]) == name
    return ((rec["contact_mask"][:, sel] >> np.uint32(rec["meta"]["substeps"] - 1)) & 1).any(1)


def identity_breaks(rec):
    """"几何 且 支撑接触 = 谓词"不成立的步（从 1 数）。"""
    return [int(t) + 1 for t in np.flatnonzero((same_time_geometry(rec) & support_last(rec)) != rec["pred"])]


def fail_class(r):
    """主口径失败归哪一类：1～5；成功为 None。按顺序归，互斥。"""
    if r["success"]:
        return None
    if r["r"] is None:
        return 1
    if r["r2"] is None:
        return 2 if r["arrived"] is False else 3
    return 4 if not r["end_pred"][0] else 5


def row_of(rec):
    row, m = hs.row_of(rec), rec["meta"]
    c = m["start_checks"][0] if m["r"] is not None and m["start_checks"] else None
    row["threshold"] = c["threshold"] if c else None
    row["arrived"] = bool(c["dist_after"] <= c["threshold"]) if c and c["repositioned"] else None
    row["same_time"] = bool(same_time_geometry(rec)[-1] and rec["pred2"][-1]) if m["chain"] == "S" else None
    row["fail"] = fail_class(row)
    return row


# ======================================================================
# 报表
# ======================================================================
def arrive_pairs(rows):
    """每条链三组：只在两支都启动了移位的回合里，移位到没到位 → [{chain, a, b, n, both_ok, only_a, only_b, neither}]（only_a = 只有 a 没到位）。"""
    out = []
    for c in CHAINS:
        for a, b in hs.PAIRS:
            A, B = ({r["seed"]: r["arrived"] for r in rows if r["chain"] == c and r["arm"] == k and r["arrived"] is not None} for k in (a, b))
            v = [(A[s], B[s]) for s in sorted(A.keys() & B.keys())]
            out.append({"chain": c, "a": a, "b": b, "n": len(v), "both_ok": v.count((True, True)), "only_a": v.count((False, True)),
                        "only_b": v.count((True, False)), "neither": v.count((False, False))})
    return out


def same_time_pairs(rows):
    """S 链三组的胜负数（同一时点几何且炉子开着）。"""
    out = []
    for a, b in hs.PAIRS:
        x, y, _ = hs.align(rows, "S", a, b, "same_time")
        out.append({"a": a, "b": b, "n": len(x), "win": sum(p and not q for p, q in zip(x, y)), "lose": sum(q and not p for p, q in zip(x, y))})
    return out


def report(rows, breaks):
    """补的报表里不需要配对的部分。breaks：{回合的文字: 不成立的步}，只收 S 链；steps 是核过的步数。"""
    G = hs.groups(rows)
    out = ["### 主口径失败的分类（按顺序归，互斥）", ""] + hs.table(
        ["链 · 支", "回合", "失败", *FAILS, "③ 里没有启动移位的"],
        [[hs.group_name(c, a), len(g), sum(not r["success"] for r in g), *(sum(r["fail"] == k for r in g) for k in range(1, 6)),
          sum(r["fail"] == 3 and r["arrived"] is None for r in g)] for c, a, g in G])
    for c, a, g in G:
        by = [f"{FAILS[k - 1][0]} " + "、".join(str(r["episode"]) for r in g if r["fail"] == k) for k in range(1, 6) if any(r["fail"] == k for r in g)]
        out += [f"- {hs.group_name(c, a)} 失败的回合编号：" + ("；".join(by) if by else "没有") + "。"]
    odd = [r for r in rows if r["fail"] == 5]
    out += [f"- ⑤ 逐个列出：{len(odd)} 个" + "".join(f"；{hs.episode_text(r)}" for r in odd) + "。", ""]
    out += ["### 移位没到位（不论成败，不从主差里扣掉）", ""] + hs.table(
        ["链 · 支", "实际启动移位", "没到位", "没到位、主口径仍成功的", "没到位的回合编号"],
        [[hs.group_name(c, a), sum(r["arrived"] is not None for r in g), sum(r["arrived"] is False for r in g), sum(r["arrived"] is False and r["success"] for r in g),
          "、".join(str(r["episode"]) for r in g if r["arrived"] is False) or "—"] for c, a, g in G])
    out += ["### S 链：同一时点几何且炉子开着（不要求接触，不说明碗已经放稳，不替代主口径）", ""] + hs.table(
        ["链 · 支", "回合", "主口径成功", "同一时点几何且炉子开着", "两者不同的回合编号"],
        [[hs.group_name(c, a), len(g), sum(r["success"] for r in g), sum(r["same_time"] for r in g), "、".join(str(r["episode"]) for r in g if r["same_time"] != r["success"]) or "—"]
         for c, a, g in G if c == "S"])
    bad = {k: v for k, v in breaks["bad"].items() if v}
    out += [f"\"几何 且 支撑接触（最后一个子步）= 谓词\"逐步核了 {breaks['steps']} 步，不符 {sum(map(len, bad.values()))} 步" + "".join(f"；{k}：第 {v} 步" for k, v in bad.items()) + "。", ""]
    return out


def identity(recs):
    """S 链的全部记录逐步核"几何 且 支撑接触 = 谓词" → {steps, bad: {回合的文字: 步}}。"""
    S = [r for r in recs if r["meta"]["chain"] == "S"]
    return {"steps": sum(len(r["pred"]) for r in S), "bad": {f"{NAMES[r['meta']['arm']]} 回合 {r['meta']['episode']}": b for r in S if (b := identity_breaks(r))}}


def pair_report(rows, comp, flips):
    """补的报表里要配对的部分，和噪声诊断翻转率与不一致率的并排。"""
    name = lambda p: f"{NAMES[p['a']]} − {NAMES[p['b']]}"
    out = ["### 移位没到位的支间配对（只在两支都启动了移位的回合里比）", ""] + hs.table(
        ["链", "比较", "两支都启动", "都到位", "只有前一支没到位", "只有后一支没到位", "都没到位"],
        [[p["chain"], name(p), *(p[k] for k in ("n", "both_ok", "only_a", "only_b", "neither"))] for p in arrive_pairs(rows)])
    out += ["### S 链：同一时点几何且炉子开着，三组的胜负数（不给区间和检验）", ""] + hs.table(
        ["比较", "回合", "胜", "负"], [[name(p), p["n"], p["win"], p["lose"]] for p in same_time_pairs(rows)])
    rate = {(p["chain"], p["a"], p["b"]): (p["win"] + p["lose"]) / p["n"] for p in comp if p["metric"] == "success"}
    out += ["### 噪声诊断的翻转率与配对差的不一致率并排（主口径；只作参照，不从差里减）", ""] + hs.table(
        ["链", "只换第二段噪声，翻了", *(f"{NAMES[a]} − {NAMES[b]} 的不一致率" for a, b in hs.PAIRS)],
        [[c, f"{f['only_formal'] + f['only_noise']}/{f['n']} = {(f['only_formal'] + f['only_noise']) / f['n']:.1%}", *(f"{rate[c, a, b]:.1%}" for a, b in hs.PAIRS)] for c, f in flips.items()])
    return out


# ======================================================================
# 核对
# ======================================================================
def whole_diff(a, b):
    """整条物理轨迹不同的项（支的名字、done_hold 这类元数据不比）。"""
    T = len(a["action_cmd"])
    return ["总步数"] if len(b["action_cmd"]) != T else hs.prefix_diff(a, b, T, hs.CHAIN_KEYS)


def same_step(recs):
    """同一条链、同一回合，任意两支恰好在同一步交接的 → (对数, 步数, 不同的列表)。"""
    by, n, steps, bad = {}, 0, 0, []
    for r in recs:
        by.setdefault((r["meta"]["chain"], r["meta"]["episode"]), {})[r["meta"]["arm"]] = r
    for (c, ep), A in sorted(by.items()):
        have = [a for a in ARMS if a in A and A[a]["meta"]["r"] is not None]
        for i, a in enumerate(have):
            for b in have[i + 1:]:
                if A[a]["meta"]["r"] == A[b]["meta"]["r"]:
                    d = whole_diff(A[a], A[b])
                    n, steps = n + 1, steps + len(A[a]["action_cmd"])
                    bad += [[c, ep, a, b, A[a]["meta"]["r"], d]] if d else []
    return n, steps, bad


def noise_prefix(formal, noise):
    """→ (回合数, 步数, 不同的列表, 交接了的回合数, 其中第二段轨迹确实变了的)。"""
    main = {(r["meta"]["chain"], r["meta"]["episode"]): r for r in formal if r["meta"]["arm"] == "p10"}
    n = steps = handed = changed = 0
    bad = []
    for x in noise:
        m = x["meta"]
        y = main[m["chain"], m["episode"]]
        d = [k for k in ("seed", "start", "r", "start_checks") if m[k] != y["meta"][k]]
        if m["r"] is None:
            k = len(x["action_cmd"])
            d += whole_diff(x, y)
        else:
            k = m["r"] + (m["start_checks"][0]["steps"] if m["start_checks"][0]["repositioned"] else 0)
            d += hs.prefix_diff(x, y, k, hs.CHAIN_KEYS)
            handed, changed = handed + 1, changed + bool(hs.trajectory_diff(x, y))
        n, steps = n + 1, steps + k
        bad += [[m["chain"], m["episode"], m["r"], k, d]] if d else []
    return n, steps, bad, handed, changed


def start_of(rec):
    """一个记录的起点 → {flat, desc, ckpt, 设施三项}。V2.1 与小闭环的记录都能用；只取第 0 行。"""
    m = rec["meta"]
    return {"flat": np.asarray(rec["flat"])[0], "desc": m.get("start_desc", m["start"]), "ckpt": m["ckpt_sha256"], **{k: rec[k] for k in FIXTURES}}


def starts(recs, old):
    """old(链, 起点编号) → V2.1 同一起点的几个 start_of。→ {episodes, compared, starts: {链: 核到几个起点}, bad}。"""
    cache, seen, bad, compared = {}, {c: set() for c in CHAINS}, [], 0
    for r in recs:
        m = r["meta"]
        key = m["chain"], m["start"]
        if key not in cache:
            cache[key] = old(*key)
        x = start_of(r)
        seen[m["chain"]].add(m["start"])
        for j, y in enumerate(cache[key]):
            d = [] if hs.same(x["flat"], y["flat"]) else ["flat"]
            d += [k for k in ("desc", "ckpt") if x[k] != y[k]]
            if m["chain"] == "D":
                d += [k for k in FIXTURES if (x[k].tolist() != y[k].tolist() if k == "fixture_names" else not hs.same(x[k], y[k]))]
            compared += 1
            bad += [[m["chain"], m["arm"], m["episode"], m["start"], j, d]] if d else []
    return {"episodes": len(recs), "compared": compared, "starts": {c: len(v) for c, v in seen.items()}, "bad": bad}


if __name__ == "__main__":
    row = {"success": False, "r": 5, "r2": None, "arrived": False, "end_pred": [True, False]}
    assert [fail_class(dict(row, **k)) for k in ({"success": True}, {"r": None}, {}, {"arrived": None}, {"r2": 9, "end_pred": [False, True]}, {"r2": 9})] == [None, 1, 2, 3, 4, 5]
    print("补的报表自检通过（各条核对的例子见 tests/test_handoff_extra.py）")
