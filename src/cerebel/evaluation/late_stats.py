"""看得晚、看得抖（Q）的核对、数法、判据、预测、报表（设计见 docs/gen2/late.md 第 5～8 节和登记）。只用 numpy，离线读逐步记录，不载入中间层；只有 feeds 要用 torch 拼五样，叫到的时候才载入。

和跑批那边分开写的，都不从 late_design、late 取：
registered  该跑哪些：几支、晚几步、抖几毫米、各几个编号从设计原文读；N 摆不成的从 N 的旧记录里认
seen        看到的，从真的状态和另造的抖的表重拼：一份记录，state_ 开头的换成看到的。账、门、认、喂的，都拿它照 P 的核法重算
holding、forward  哪几步算拿着，推出来的位置、朝向：只从手自己的记录算，转动自己写
parted      和“准”的同编号，喂的、账第一次不同在第几步；upto 把那以前的逐位比一遍
arm         一支一份；事件、碰倒、接触照 P、N 的读法，都用真的状态，另加账拆成没认的和欠着的、门漏了多少、没动也认了几次、响应、两个拿起来、推的
时间：环境步从 1 数，按步的数组第 s 步在第 s − 1 行，状态的第 s 行是第 s 步执行之后，第 0 行是起始；第 n 份报告就是第 n 行。
"""
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from cerebel.evaluation import again_stats as gt
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import align_stats as st
from cerebel.evaluation import blur_stats as bt
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.align_design import GOAL, HERE, NOW, THING

DOC = Path(__file__).resolve().parents[3] / "docs/gen2/late.md"
P, P_COMMIT = "runs/gen2_again", "aa8daef"                          # P 的旧记录在哪，在哪个提交上跑的；N、J 的照 again_stats
ZERO, EXACT, PUSH = "zero", "exact", "push4"
NAMES = {"低档": "low", "只晚 2": "late2", "只抖 2": "jitter2", "高档": "high", "只晚 4": "late4", "只抖 5": "jitter5", "只晚 4·推": PUSH}      # 设计第 4 节表里的名字 → 文件名里的
SEES = tuple(NAMES.values())
SAY = {EXACT: "准", **{v: k for k, v in NAMES.items()}}
SHAKEN = ("low", "jitter2", "high", "jitter5")                      # 抖不是 0 的
TIERS = {"低档": ("low", "late2", "jitter2"), "高档": ("high", "late4", "jitter5")}      # 合起来，只晚，只抖
INSTR, SCALE = wt.INSTR, {}                                         # SCALE：缩小的假批次才用 {设计里的个数: 缩小以后的}
CELLS = wt.CELLS                                                    # 九格：原位 #1、#2、#7、#9，去抓滑开 #1、#2、#7，拿着走滑开 #7、#9
CALM, MOVE = CELLS[:4], CELLS[4:]
GROUPS = {"平时": CALM, "滑开": MOVE, "九格": CELLS}
PLACE = {HERE: "原位", THING: "去抓滑开", GOAL: "拿着走滑开"}
FEW, STILL = 200, 100                                               # 各支都有的前几个；原位的“准”，前几个用 P 的
SEED_NOISE, SEED_DRAW, OWNER = 20270901, 20270902, [4, 4, 4, 4, 5, 5, 6]
WIDE, STEADY, SAME_MM, SAME_RAD = 0.002, 0.0005, 1e-9, 1e-9         # 拿着：两指还隔着几米，一步变了不到几米；推出来的差不到几毫米、几弧度
QUIET, STALL_N, STALL_HAND, STALL_THING, STALL_JOINT = 0.001, 40, 0.02, 0.01, 0.01      # 真的没动：几米以内；中层自带的停滞：几步，手、东西、关节各动不到多少
FAR_MM, HAND_MM, THING_MM = 10.0, 2.0, 0.2                          # 账差多少毫米以上另数；说拿着，手走了几毫米以上、它走了不到几毫米
FIRST_N, LAGS = (1, 2, 3, 4), range(7)                              # 响应：第几份报告，滞后几步
LINE = {"一": ("lo", -5), "二": ("lo", -5), "三": ("hi", 2), "高一": ("lo", -5), "高二": ("lo", -5), "高三": ("hi", 2), "五": ("lo", 0)}      # 看哪一端，线，百分点
MAIN_, HIGH_ = ("一", "二", "三"), ("高一", "高二", "高三")
NEW_META = ("see", "late", "jitter", "sigma", "push", "noise", "sensed")      # meta 里新加的
SEEN_COLUMNS, PUSH_COLUMNS = ("late_things", "late_sites", "late_given"), ("late_hold", "late_fwd_pos", "late_fwd_quat", "late_used")
KNOWN = {"P 主要的更新": {"thing #1": (395, 397), "thing #2": (330, 400), "thing #7": (285, 400), "goal #7": (324, 400), "goal #9": (388, 400)}, "N 原位": (1472, 1600), "J 原位照现在": (1376, 1600), "会重新认的": [[9, 91]]}      # 先拿旧记录对自己的数法（登记 h、i）
cell_of, arm_of = wt.cell_of, lambda a, see: f"{a}_{see}"
name = lambda a, k: f"{PLACE[a]} #{k} {wt.SHORT[k]}"
COLD, NOW_ = "cold", "now"                                          # 外面的参照：P 的冻结，J 的现在


# ======================================================================
# 该跑哪些
# ======================================================================
def settings(text=None):
    """→ {哪一支: (晚几步, 抖几毫米, 推不推, 几个编号)}，{滑哪样: 第几步以后起滑}。从设计原文第 3、4 节读。"""
    text = text or DOC.read_text()
    part, small = text[text.index("## 4. 跑什么"): text.index("## 5. 怎么算")], lambda n: SCALE.get(int(n), int(n))
    out = {}
    for word, see in NAMES.items():
        late, jitter, hand, many = re.search(rf"\| (?:\*\*)?{re.escape(word)}(?:\*\*)? \| (\d+) \| (\d+)(?: 毫米)? \| (照看到的|随手推) \| (\d+) \|", part).groups()
        out[see] = int(late), int(jitter), hand == "随手推", small(many)
    late, jitter, many = re.search(r"只用来核对的：晚 (\d+)、抖 (\d+)、随手推开着，九格各前 (\d+) 个", part).groups()
    out[ZERO] = int(late), int(jitter), True, small(many)
    places = re.search(r"九格：原位 ([#\d、]+)；去抓滑开 ([#\d、]+)；拿着走滑开 ([#\d、]+)。", part).groups()
    if tuple((a, int(k)) for a, v in zip((HERE, THING, GOAL), places) for k in re.findall(r"#(\d+)", v)) != CELLS:
        raise ValueError("设计里的九格对不上")
    grab = re.search(r"去抓走完第 (\d+) 步起滑；真的拿起来就滑。", text).group(1)
    return out, {HERE: None, THING: int(grab), GOAL: 0}


def registered(lost, text=None):
    """→ [{path, batch, file, see, slide, after, way, instr, episode, late, jitter, push}]。lost：N 摆不成的 {(场景, 指令, 编号)}，从 N 的旧记录里认。"""
    arms, when = settings(text)
    return [one(see, a, k, e, when[a], *v[:3]) for see, v in arms.items() for a, k in CELLS for e in range(v[3]) if (a, k, e) not in lost]


def one(see, a, k, e, after, late, jitter, push):
    batch, tag = {ZERO: "zero", "low": "low"}.get(see, "rest"), {HERE: "here", THING: f"grab{after or 0:02d}", GOAL: f"carry{after or 0:02d}"}[a]
    file = f"steps/{tag}_{gt.AGAIN if see == ZERO else see}_i{k:02d}_ep{e:03d}.npz"
    return {"path": f"{batch}/{file}", "batch": batch, "file": file, "see": see, "slide": None if a == HERE else a, "after": after, "way": gt.AGAIN, "instr": k, "episode": e, "late": late, "jitter": jitter, "push": push}


where = lambda x: x["slide"] or HERE


def exact_path(a, k, e):
    """准：滑开的用 P 的 main 更新；原位前 STILL 个用 P 的 still，别的用 N 的原位。"""
    if a == HERE and e >= SCALE.get(STILL, STILL):
        return gt.n_path(HERE, k, e)
    tag = {HERE: "still/steps/here", THING: "main/steps/grab10", GOAL: "main/steps/carry00"}[a]
    return f"{P}/{tag}_{gt.AGAIN}_i{k:02d}_ep{e:03d}.npz"


def beside_path(a, k, e):
    """外面的参照：滑开的是 P 主要的冻结，原位是 J 的现在。"""
    return f"{gt.J}/here/steps/here_{NOW}_i{k:02d}_ep{e:03d}.npz" if a == HERE else f"{P}/main/steps/{ {THING: 'grab10', GOAL: 'carry00'}[a]}_{gt.WALK}_i{k:02d}_ep{e:03d}.npz"


def many_ids():
    return SCALE.get(400, 400)


# ======================================================================
# 看到的、拿着、推
# ======================================================================
def table(k, e):
    """抖的表，照登记的公式另造一份。"""
    return np.random.default_rng([SEED_NOISE, k, e]).standard_normal((1001, 7, 3))


def seen(rec, E, late, jitter):
    """真的一份记录 → 看到的一份：只有四样东西、标记点、关节那几列不同。"""
    n = np.arange(len(rec["state_obj_pos"]))
    V = dict(rec, **{f"state_{k}": rec[f"state_{k}"][np.maximum(n - late, 0)] for k in ("obj_pos", "obj_quat", "site_pos", "fixture_qpos")})
    if jitter:
        shake = jitter / 1000 * E[n]
        V["state_obj_pos"], V["state_site_pos"] = V["state_obj_pos"] + shake[:, :4], V["state_site_pos"] + shake[:, OWNER]
    return V


def lifted(rec):
    """真的拿起来在第几步：实发合，比开局高，两指还隔着。"""
    q = rec["state_gripper_qpos"][1:]
    return st.first_if((rec["action_cmd"][:, 6] > 0) & (st.rise(rec)[1:] > ad.LIFT) & (q[:, 0] - q[:, 1] >= ad.GRIP_MIN))


def holding(rec):
    """每一行算不算拿着 [T+1]。"""
    q, c, on = rec["state_gripper_qpos"], rec["action_cmd"][:, 6], [False]
    g = q[:, 0] - q[:, 1]
    for n in range(1, len(g)):
        on.append(bool(c[n - 1] > 0 and g[n] >= WIDE and (on[-1] or abs(g[n] - g[n - 1]) < STEADY)))
    return np.array(on)


def times(p, q):
    """四元数相乘（xyzw），先转 q 再转 p。"""
    (a, b, c, d), (x, y, z, w) = np.moveaxis(p, -1, 0), np.moveaxis(q, -1, 0)
    return np.stack([d * x + a * w + b * z - c * y, d * y - a * z + b * w + c * x, d * z + a * y - b * x + c * w, d * w - a * x - b * y - c * z], -1)


def turn_by(q, v):
    """单位四元数转一个向量。"""
    u, w = q[..., :3], q[..., 3:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def forward(rec, V, on, late):
    """要抓的那样，每一行该喂成什么 → (位置, 朝向)；on 不是真的那几行就是看到的。"""
    i = rec["meta"]["state_objects"].index(ad.JOBS[rec["meta"]["instr"]].thing)
    pos, quat, r = V["state_obj_pos"][:, i].copy(), V["state_obj_quat"][:, i].copy(), np.flatnonzero(on)
    if len(r):
        unit = lambda q: q / np.linalg.norm(q, axis=-1, keepdims=True)
        hand, Q, s = rec["state_eef_pos"], unit(rec["state_eef_quat"]), np.maximum(r - late, 0)
        turn = times(Q[r], Q[s] * [-1, -1, -1, 1])
        pos[r], quat[r] = hand[r] + turn_by(turn, pos[r] - hand[s]), times(turn, unit(quat[r]))
    return pos, quat


def apart(p, q):
    """两串四元数各差多少弧度，正负算一样。"""
    d = times(p * [-1, -1, -1, 1], q)
    return 2 * np.arctan2(np.linalg.norm(d[..., :3], axis=-1), np.abs(d[..., 3]))


def stalls(rec):
    """中层自带的停滞检测，照这份记录里的状态该在哪几步报：最近 STALL_N 步里手、每样东西、每个关节动的范围都不到线；报一次重新数；和完成、超时同一步的不算。"""
    H, O, F, T, out, last = rec["state_eef_pos"], rec["state_obj_pos"], rec["state_fixture_qpos"], len(rec["held"]), [], 0
    span = lambda x: np.linalg.norm(x.max(0) - x.min(0), axis=-1)
    over = rec["count"][-1] >= ad.TEN or rec["task"][-1] >= ad.MAX_TASK
    for s in range(STALL_N, T + 1):
        if s - last < STALL_N:
            continue
        w = slice(s - STALL_N, s + 1)
        if span(H[w]) < STALL_HAND and (span(O[w]) < STALL_THING).all() and (F[w].max(0) - F[w].min(0) < STALL_JOINT).all():
            out, last = out + [s] * (not (s == T and over)), s
    return out


# ======================================================================
# 核对：每条问题 = (哪一条, 说明)，说明里不带数值
# ======================================================================
def given(rec, V, E, line):
    """看到的：登记的几样设置、抖的表；每一份报告七项的摘要、位置，和重拼的逐位相同。"""
    m, bad = rec["meta"], []
    say = lambda what, ok: None if ok else bad.append(("看到的", what))
    say("晚几步、抖几毫米、推不推", (m["see"], m["late"], m["jitter"], m["sigma"], m["push"]) == (line["see"], line["late"], line["jitter"], line["jitter"] / 1000, line["push"]))
    say("抖的表", m["noise"] == rs.digest(E))
    want = np.array([[rs.digest(V[f"state_{k}"][n]) for k in rs.FRAMES] for n in range(len(V["state_obj_pos"]))])
    for i, k in enumerate(rs.FRAMES):
        say(f"{k} 的摘要", bool((rec["late_given"][:, i] == want[:, i]).all()))
    say("记下来的东西位置", hs.same(rec["late_things"], V["state_obj_pos"]))
    say("记下来的标记点位置", hs.same(rec["late_sites"], V["state_site_pos"]))
    return bad


def carried(rec, V, line):
    """随手推：哪几步算拿着，推出来的位置、朝向另算；没推的那几行就是看到的，逐位相同 → (问题, 拿着 [T+1], 推了 [T+1])。"""
    on, bad = holding(rec), []
    say = lambda what, ok: None if ok else bad.append(("随手推", what))
    say("哪几步算拿着", bool((rec["late_hold"] == on).all()))
    push = on & (line["late"] > 0)
    pos, quat = forward(rec, V, push, line["late"])
    say("没推的那几行，不是看到的那一份", hs.same(rec["late_fwd_pos"][~push], pos[~push]) and hs.same(rec["late_fwd_quat"][~push], quat[~push]))
    say("推出来的位置", bool((1000 * np.linalg.norm(rec["late_fwd_pos"] - pos, axis=1) < SAME_MM).all()))
    say("推出来的朝向", bool((apart(rec["late_fwd_quat"], quat) < SAME_RAD).all()))
    return bad, on, push


def frames(V, x, s, swap=None):
    """走完第 s 步以后采样该喂的两帧，照 P 减账。swap：(哪几行推了, 位置, 朝向)，先换再减。"""
    from cerebel.evaluation.align_replay import KEYS
    m, j, out = V["meta"], ad.JOBS[V["meta"]["instr"]], []
    objects, sites = m["state_objects"], m["state_sites"]
    i = objects.index(j.thing)
    for r, away in zip((max(s - 1, 0), s), gt.used(x, s)):
        f, (S, o) = {k: V[f"state_{k}"][r].copy() for k in KEYS}, x["marks"][r]
        if swap is not None and swap[0][r]:
            f["obj_pos"][i], f["obj_quat"][i] = swap[1][r], swap[2][r]
        f["eef_pos"][:2] = f["eef_pos"][:2] - S
        f["obj_pos"][i, :2] = f["obj_pos"][i, :2] - o
        for key, c in [("site_pos", sites.index(v)) for v in j.sites] or [("obj_pos", objects.index(j.goal))]:
            f[key][c, :2] = f[key][c, :2] - away
        out.append(f)
    return out


def feeds(rec, got, vec, names, cfg):
    """每一次采样喂的五样，从看到的历史和重算的减数另拼，先转成正式的格式再比字节和摘要；推的那支，不推的也拼一份 → ([(哪一条, 说明)], 比了几次, 推和不推第一次不同的那次采样在第几步)。"""
    from cerebel.evaluation.align_replay import fed
    V, x, push, m, bad, split = got["V"], got["x"], got["push"], rec["meta"], [], None
    swap = None if push is None else (push, rec["late_fwd_pos"], rec["late_fwd_quat"])
    for n, y in enumerate(m["feeds"]):
        s = y["step"] - 1
        want = fed(frames(V, x, s, swap), vec, names, cfg)
        d = [k for k in st.FED if y[k] != rs.digest(want[k])]
        d += [k for k, v in zip(wt.FULL, (want["proprio"], want["objects"][..., :3], want["sites"][..., :3])) if len(rec[k]) <= n or rec[k].dtype != v.dtype or rec[k][n].tobytes() != v.tobytes()]
        bad += [("喂的五样", k) for k in d]
        if push is not None:
            two = [bool(push[max(s - 1, 0)]), bool(push[s])]
            plain = fed(frames(V, x, s), vec, names, cfg) if any(two) else want
            other = any(plain[k].tobytes() != want[k].tobytes() for k in want)
            split = y["step"] if other and split is None else split
            bad += [] if rec["late_used"][n].tolist() == [*two, other] else [("随手推", "这次采样两帧各推了没有、喂的变了没有")]
    return sorted(set(bad)), len(m["feeds"]), split


LEDGER = ("walk_u", "walk_a", "walk_B", "walk_w", "walk_S", "walk_over")
SENT, SAMPLES = ("walk_raw", "action_cmd", "walk_sent", "held", "sampled", "gripper_action", "goal_pos", "goal_ori"), ("walk_chunk", *wt.FULL)
# action_policy 不单独比：它就是 raw 加上账里的那一点；整局一步都没加过的那支，存下来的格式还会不同
GATES = ("again_open", "again_new", "again_seen", "again_aim", "again_goal")
VIEW = ("way", "file", *NEW_META, "samples", "feeds", "calls", "walk", "heard", "events", "slide", "after", "slid")      # 和准的整局比的时候，meta 里本来就不同的


def row_at(a, b):
    """两列第一次有一行字节不同，在第几行；都一样是 None。"""
    n = min(len(a), len(b))
    if not n:
        return None
    x, y = (np.ascontiguousarray(v[:n]).view(np.uint8).reshape(n, -1) for v in (a, b))
    w = np.flatnonzero((x != y).any(1))
    return int(w[0]) if len(w) else None


def parted(rec, base):
    """喂的、账第一次不同在第几步 → (第几步, 哪一样)；从来没有不同的 → (None, None)。"""
    book = [r + 1 for c in LEDGER for r in [row_at(rec[c], base[c])] if r is not None]
    eat = next((p["step"] for i, (p, q) in enumerate(zip(rec["meta"]["feeds"], base["meta"]["feeds"])) if any(p[k] != q[k] for k in st.FED) or any(rec[k][i].tobytes() != base[k][i].tobytes() for k in wt.FULL)), None)
    first = min([*book, *([eat] if eat else [])], default=None)
    return (None, None) if first is None else (first, "喂的" if first == eat else "账")


def upto(rec, base, t, rule, own=False):
    """第 t 步以前逐位相同：状态到第 t − 1 行，命令、账到第 t − 1 步，采样是第 t 步以前的。t 是 None：两边都有的列比到底。own：两支看到的本来就该一样（推和不推），看到的、门、认、历史也比。→ [(哪一条, 说明)]"""
    a, b, view = rec["meta"], base["meta"], () if own else ("again_used", *GATES, *SEEN_COLUMNS)
    if t is None:
        bad = [k for k in sorted({*rec} & {*base} - {"meta", *view}) if not hs.same(rec[k], base[k])]
        skip = {*wt.SKIP, "file", "see", "push"} if own else {*wt.SKIP, *VIEW}
        return [(rule, y) for y in bad + [f"meta 的 {k}" for k in sorted({*a} & {*b} - skip) if a[k] != b[k]]]
    rows, steps = (*hs.STATE_KEYS, *(SEEN_COLUMNS if own else ())), (*SENT, *LEDGER, "again_point", "slide_on", *((*GATES, "late_won") if own else ()))
    bad = [k for k in rows if not hs.same(rec[k][:t], base[k][:t])] + [k for k in steps if k in rec and k in base and not hs.same(rec[k][:t - 1], base[k][:t - 1])]
    i, j = (sum(y["step"] < t for y in z["samples"]) for z in (a, b))
    keep = lambda y: {k: v for k, v in y.items() if own or not k.startswith(("hist", "now"))}
    bad += ["采样的次数"] * (i != j) + [k for k in (*SAMPLES, *(("again_used",) if own else ())) if not hs.same(rec[k][:i], base[k][:j])]
    return [(rule, y) for y in bad + [f"meta 的 {k}" for k in ("samples", "feeds", "calls") if list(map(keep, a[k][:i])) != list(map(keep, b[k][:j]))]]


def whole(rec, old):
    """零误差的，和 P 的旧记录整局逐位相同：meta 只除掉提交号、批次名、用时、进程号和这次新加的几项。"""
    a, b, new = rec["meta"], old["meta"], {*SEEN_COLUMNS, *PUSH_COLUMNS, "late_won"}
    bad = [k for k in sorted({*rec, *old} - {"meta", *new}) if k not in rec or k not in old or not hs.same(rec[k], old[k])]
    return [("零误差", y) for y in bad + [f"meta 的 {k}" for k in sorted({*a, *b} - {*wt.SKIP, *NEW_META}) if k not in a or k not in b or a[k] != b[k]]]


COUNTS = {"局": "看到的，另拼（局）", "份": "看到的，每份报告七项的摘要（份）", "账": "账、门、认，从看到的逐列重算（局）", "步": "账、门、认（步）", "滑": "真的拿起来、该滑哪几步、为什么停（局）", "平移": "平移前后的整份状态（次）", "采样": "喂的五样，从看到的历史另拼（次采样）", "历史": "看到的历史（次采样）", "叫": "叫模型以前、以后，历史和当前状态（次采样）", "推": "随手推：哪几步拿着、推成什么（局）", "推 行": "随手推，推了的（行）",
          "对准": "和准的同编号，逐位比到喂的、账第一次不同以前（局）", "对不推": "推和不推的同编号，逐位比到喂的真的不同以前（对）", "零": "零误差的，和 P 整局逐位相同（局）", "起点": "起点、滑的向量，和准的同编号（局）", "随机流": "随机流，和准的同编号（局）", "随机流 次": "随机流（次采样）", "停滞": "中层自己报的停滞，照看到的另算（局）", "点": "控制器用的那个点（局）", "点 步": "控制器用的那个点（步）", "成没成": "成立没有，中层那边判的和照真的场景另读的（步）", "超过": "策略原来的有没有超过 ±1（局）", "没停": "没有一步是停着的，自己前后对得上（局）", "坏数": "非有限数（局）", "旧": "旧记录是不是该配的那一局（局）", "顶": "N 原位照 P 的规矩重算，会不会重新认（局）", "逐局": "另写的脚本，逐局比（支）"}


def check(rec, line, base, vec):
    """一局的全部核对，喂的五样、推和不推比除外 → {n：核了多少, bad, x：重算的账, V：看到的, lift：真的拿起来, hold、push, part}。base：准的同编号，零误差的就是 P 的那一局。遇到不过的接着核完，只有长度不对的没法往下核。"""
    n, m, T, calls = Counter(), rec["meta"], len(rec["action_cmd"]), len(rec["meta"]["samples"])
    want = {**dict.fromkeys((*wt.COLUMNS, "slide_on", "again_point", "late_won", *GATES), T), **dict.fromkeys(SEEN_COLUMNS, T + 1), **dict.fromkeys((*SAMPLES, "again_used"), calls), **(dict(zip(PUSH_COLUMNS, (T + 1, T + 1, T + 1, calls))) if line["push"] else {})}
    bad = [("长度", y) for y in bt.lengths(rec)] + [("长度", k) for k, size in want.items() if k not in rec or len(rec[k]) != size] + [("长度", k) for k in ("slide_step", "slide_before", "slide_after") if k not in rec] + [("长度", f"不推的却有 {k}") for k in PUSH_COLUMNS if not line["push"] and k in rec]
    if bad:
        return {"n": n, "bad": bad, "x": None}
    E, a = table(line["instr"], line["episode"]), where(line)
    V = seen(rec, E, line["late"], line["jitter"])
    x, lift = gt.replay(V, True), lifted(rec)
    bad += given(rec, V, E, line) + gt.ledger(V, x, True) + wt.truth(V)
    bad += [("什么时候换、什么时候不加", "看到的拿起来在第几步")] * (m["sensed"] != x["changed"])
    n.update({"局": 1, "份": T + 1, "账": 1, "步": T, "历史": calls, "叫": len(m["calls"])})
    hold = push = None
    if line["push"]:
        d, hold, push = carried(rec, V, line)
        bad += d
        n.update({"推": 1, "推 行": int(push.sum())})
    real = {"changed": lift}                                        # 滑的那一层只认真的；和中层认的不要求一样
    bad += gt.slides(dict(rec, meta=dict(m, walk=real)), real, line, vec)
    n.update({"滑": 1, "平移": len(rec["slide_step"])})
    part = (None, None)
    if line["see"] == ZERO:
        bad += whole(rec, base)
        n["零"] += 1
    else:
        part = parted(rec, base)
        bad += upto(rec, base, part[0], "分开以前和准的")
        n["对准"] += 1
    bad += wt.same_start(rec, base) + [("起点", v) for v in st.placed_check(rec, None)] + [("起点", "种子、第几个起点")] * ((m["seed"], m["start"]) != (base["meta"]["seed"], base["meta"]["start"]))
    bad += [("起点", "滑的向量和准的不同")] * (a != HERE and m["slid"]["piece"] != base["meta"]["slid"]["piece"])
    n["起点"] += 1
    d, many = gt.noise(rec, base)
    bad += d + gt.point(rec)
    n.update({"随机流": 1, "随机流 次": many, "点": 1, "点 步": T})
    bad += [("停滞", "中层自己报的，和照看到的另算的不同")] * ([y["step"] for y in m["events"] if y["kind"] == "stalled"] != stalls(V))
    bad += [("判成没成", "中层那边判的，和外面照真的场景读的不同")] * bool((rec["late_won"] != (rec["own"] == 1)).any())
    bad += [("策略原来的超过 ±1", "有的步超过")] * bool((np.abs(rec["walk_raw"]) > 1).any())
    bad += [("采样", "叫模型的步和采样的步对不上")] * ([v["step"] for v in m["calls"]] != [v["step"] for v in m["samples"]])
    plain = dict(rec, meta=dict(m, way=NOW))                        # 从头到尾不停，照"现在"推该停在哪：一步都没有
    bad += [("停" if rule in ("停在哪几步", "挪手的账") else rule, what) for rule, what in bt.alone(plain, plain, Counter())] + [("停", "有的步是停着的")] * bool((rec["held"] != 0).any())
    bad += [("非有限数", v) for v in bt.finite(rec, np.zeros(T, int))]
    n.update({"停滞": 1, "成没成": T, "超过": 1, "没停": 1, "坏数": 1})
    return {"n": n, "bad": bad, "x": x, "V": V, "lift": lift, "hold": hold, "push": push, "part": part}


def matched(rec, a, k, e, who):
    """旧记录是不是该配的那一局 → 不对的。who：准，或者外面的参照。"""
    m, still = rec["meta"], a == HERE and who == EXACT and e < SCALE.get(STILL, STILL)
    if a == HERE and who == COLD:                                   # J 的现在
        want, commit = {"layout": HERE, "way": NOW, "file": f"steps/here_{NOW}_i{k:02d}_ep{e:03d}.npz", "batch": "here"}, gt.J_COMMIT
    elif a == HERE and not still:                                   # N 的原位
        want, commit = {"layout": HERE, "way": gt.WALK, "file": f"steps/here_{gt.WALK}_i{k:02d}_ep{e:03d}.npz", "batch": gt.WALK}, gt.N_COMMIT
    else:
        way, tag = gt.WALK if who == COLD else gt.AGAIN, {HERE: "here", THING: "grab10", GOAL: "carry00"}[a]
        want, commit = {"layout": HERE, "way": way, "file": f"steps/{tag}_{way}_i{k:02d}_ep{e:03d}.npz", "batch": "still" if a == HERE else "main", "slide": None if a == HERE else a, "after": {HERE: None, THING: 10, GOAL: 0}[a]}, P_COMMIT
    want |= {"instr": k, "episode": e, "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS, "git_dirty": False}
    return [f"{y} 不对" for y, v in want.items() if m.get(y, "没有") != v] + ["不是那个提交上跑的"] * (not str(m.get("git_commit", "")).startswith(commit))


# ======================================================================
# 一支一份
# ======================================================================
def exact_of(rec):
    """准的那一局 → 同 check 的样子：看到的就是真的。N 没有的那几列，从它的状态照 P 重建。"""
    return {"x": gt.replay(rec, True), "V": rec, "lift": lifted(rec), "hold": None, "push": None, "part": (None, None)}


def arm(rec, got, line):
    """一支。line：清单里的一项；准的给 {late: 0, jitter: 0, push: False, slide}。都用真的状态，只有门、认、换目标是中层照看到的定的。"""
    x, L, a, k, late, T = got["x"], got["lift"], line["slide"], rec["meta"]["instr"], line["late"], len(rec["action_cmd"])
    events = lambda v: dict(rec, meta=dict(rec["meta"], events=[{"kind": "stalled", "step": s} for s in v]))
    out = gt.arm(events(stalls(rec))) | {"said": gt.slow(rec)[1]}
    c, (thing, goal), old, hand = rec["action_cmd"][:, 6], gt.points(rec), [np.array(v) for v in ad.JOBS[k].old], rec["state_eef_pos"]
    true, S = {THING: thing[:, :2] - old[0], GOAL: goal[:, :2] - old[1]}, np.concatenate([np.zeros((1, 2)), x["S"]])
    aim, mm = np.concatenate([x["D1"][None], x["aim"]]), lambda v: 1000 * float(np.hypot(*v))
    close, let, sensed = out["close"], None if L is None else st.first_if(c < 0, L), x["changed"]

    def books(which, s):
        """第 s 步那条命令以前：[真的离账上, 没认的, 欠着的]；中层还没换目标的，后两样拆不开。"""
        if s is None:
            return None
        r = s - 1
        known = which == THING or sensed is not None and sensed <= r
        return [mm(true[which][r] - S[r]), *((mm(true[which][r] - aim[r]), mm(aim[r] - S[r])) if known else (None, None))]
    shut = {which: [r, why, mm(true[which][r] - aim[r])] for which, r, why in x["shut"]}
    calm, mark, src = {THING: 0, GOAL: 0}, {THING: 0, GOAL: sensed}, lambda n: max(n - late, 0)
    for which, n, _ in x["news"]:                                   # 这次认的和上次认的，两份报告取的真的那两帧
        calm[which] += bool(np.hypot(*(true[which][src(n)] - true[which][src(mark[which])])) <= QUIET)
        mark[which] = n
    end = shut[THING][0] if THING in shut else T                    # 去抓那道门关的那一步为止
    step = lambda v: np.hypot(*np.diff(v, axis=0).T)
    mean = lambda v: float(v.mean()) if len(v) else None
    m = rec["meta"]
    out |= {"true": L, "sensed": sensed, "let": let, "over": x["over_at"], "grab": books(THING, close), "carry": books(GOAL, let), "door grab": shut.get(THING), "door carry": shut.get(GOAL), "news": [sum(w == v for w, *_ in x["news"]) for v in (THING, GOAL)], "calm": [calm[THING], calm[GOAL]],
            "ledger": mean(1000 * step(S[:end + 1])), "command": mean(step(rec["action_cmd"][:end, :2])), "hand": mean(1000 * step(hand[:end + 1, :2])), "part": got["part"][0], "part by": got["part"][1], "resp": None, "pieces": None, "first": None, "why": None, "robot": None, "other": None, "drift": None, "push": None}
    if line["jitter"]:
        E = table(k, rec["meta"]["episode"])
        w = line["jitter"] * E[list(FIRST_N), m["state_objects"].index(ad.JOBS[k].thing), :2]      # 毫米
        out["resp"] = [[float(sum(1000 * (hand[n + i, :2] - hand[n + i - 1, :2]) @ v for n, v in zip(FIRST_N, w))) for i in LAGS], float((w ** 2).sum())]
    if a is not None:
        s, slid = rec["slide_step"].tolist(), m["slid"]
        if a == GOAL and s:                                         # 目的地自己被推多远：减掉一共滑的那一段
            i = m["state_objects"].index(ad.JOBS[k].goal)
            out["pushed"] = 1000 * float(np.linalg.norm(rec["state_obj_pos"][-1, i] - rec["state_obj_pos"][0, i] - len(s) * np.array(slid["piece"])))
        here = [rec[f"slide_{v}"][:, slice(*st.COLS[slid["name"], "位置"])] for v in ("before", "after")]
        gone = [1000 * float(np.linalg.norm(v)) for v in here[0][1:] - here[1][:-1]]
        out |= {"pieces": len(s), "first": s[0] if s else None, "why": slid["why"], "robot": any(gt.ROBOT_ROOT in h for h in slid["hits"]), "other": any(set(h) - {gt.ROBOT_ROOT} for h in slid["hits"]), "drift": max(gone, default=0.0) if s else None}
    if line["push"] and late:
        i, on = m["state_objects"].index(ad.JOBS[k].thing), got["push"]
        X, seen_, fwd = rec["state_obj_pos"][:, i], got["V"]["state_obj_pos"][:, i], rec["late_fwd_pos"]
        rows = range(close, let or T + 1) if close is not None else range(0)      # 合爪那条执行完，到真的拿起来以后第一次张爪那条以前
        far = lambda v: 1000 * float(np.linalg.norm(v[rows] - X[rows], axis=1).sum()) if len(rows) else 0.0
        go, stay = (1000 * np.linalg.norm(np.diff(v, axis=0), axis=1) for v in (hand, X))
        out["push"] = [int(on.sum()), int(rec["late_used"][:, :2].any(1).sum()), int(rec["late_used"][:, 2].sum()), len(rows), far(seen_), far(fwd), int((on[1:] & (go >= HAND_MM) & (stay < THING_MM)).sum())]
    return out


BASE_KEYS = (*gt.BASE_KEYS, "said")
MINE_KEYS = ("true", "sensed", "let", "over", "grab", "carry", "door grab", "door carry", "news", "calm", "ledger", "command", "hand", "part", "part by", "resp", "pieces", "first", "why", "robot", "other", "drift", "push")
KEY_SAY = {k: gt.KEY_SAY[k] for k in gt.BASE_KEYS} | dict(zip(("said", *MINE_KEYS), ("中层自己报的停滞在第几步", "真的拿起来", "看到的拿起来", "真的拿起来以后张爪", "第几步起不加", "合爪以前的账", "张爪以前的账", "去抓的门", "拿着走的门", "认了几次", "没动也认了几次", "账每步变多少", "命令每步变多少", "手每步走多少", "和准的第几步分开", "因为哪样分开", "响应", "滑了几段", "第几步滑第一段", "为什么停", "滑的时候碰着机器人", "滑的时候碰着别的", "自己走掉多少", "推的几样")))


def brief(rec):
    """外面的参照只要两样。"""
    return {"success": bool((rec["own"] == 1).any()), "bump": wt.knocked(rec)[0]}


# ======================================================================
# 报表里的数
# ======================================================================
half, nine, have = wt.half, wt.nine, wt.have


def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, ad.STARTS, (wt.DRAWS, len(INSTR), ad.STARTS))


def pair(cells, x, y):
    return [(cell_of(a, k), k, arm_of(a, x), arm_of(a, y)) for a, k in cells]


def cross(rows, cells, tier, pick, key="success"):
    """交互：合起来 − 只晚 − 只抖 + 准，四支都有的前 FEW 个，同一次抽的起点。"""
    G = []
    for a, k in cells:
        w = [(r["start"], [r["arms"].get(arm_of(a, s)) for s in (*tier, EXACT)]) for r in rows if r["instr"] == k and r["episode"] < FEW]
        G.append((k, [(s, int(p[key]) - int(q[key]) - int(u[key]) + int(v[key])) for s, (p, q, u, v) in w if p and q and u and v]))
    blank = {"diff": None, "lo": None, "hi": None, "empty": 0}
    return {"n": sum(len(g) for _, g in G), **(wt.spread(G, pick) or blank), "each": {cell_of(*c): None if not g else Fraction(100 * sum(d for _, d in g), len(g)) for c, (_, g) in zip(cells, G)}}


def tests(rows, pick):
    C = {i: wt.contrast(rows, pair(g, see, EXACT), pick, key, most=most) for see, names, most in (("low", MAIN_, None), ("high", HIGH_, FEW)) for i, g, key in zip(names, (CALM, MOVE, CELLS), ("success", "success", "bump"))}
    C["五"] = wt.contrast(rows, pair(CELLS, PUSH, "late4"), pick, most=FEW)
    for see in SEES:
        C |= {f"{see} {w}": wt.contrast(rows, pair(g, see, EXACT), pick, most=FEW) for w, g in GROUPS.items()} | {f"{see} 碰倒": wt.contrast(rows, pair(CELLS, see, EXACT), pick, "bump", most=FEW)}
    C |= {"外面 滑开": wt.contrast(rows, pair(MOVE, "high", COLD), pick, most=FEW), "外面 原位": wt.contrast(rows, pair(CALM, "high", COLD), pick, most=FEW)}
    X = {f"{t} {w}": cross(rows, g, tier, pick) for t, tier in TIERS.items() for w, g in GROUPS.items()} | {f"{t} 碰倒": cross(rows, CELLS, tier, pick, "bump") for t, tier in TIERS.items()}
    return C, X, {i: passes(C[i], i) for i in LINE}


def passes(c, i):
    """正好碰线算没过；没有区间也算没过。"""
    end, line = LINE[i]
    return bool(c[end] is not None and (c[end] > line if end == "lo" else c[end] < line))


def group(rows, a, k, see, few=None):
    return have([r["arms"].get(arm_of(a, see)) for r in rows if r["instr"] == k and (few is None or r["episode"] < few)])


def won_table(rows):
    """每一格、每一支做成多少：全部的，和各支都有的前 FEW 个；做成的第几步第一次成立（中位）。"""
    out = {}
    for a, k in CELLS:
        out[cell_of(a, k)] = {see + part: {"n": len(g), "won": sum(x["success"] for x in g), "at": half([x["at"] for x in g if x["success"]])} for see in (EXACT, *SEES) for part, few in (("", None), (" 前", FEW)) for g in [group(rows, a, k, see, few)]}
    return out


WHO_LIFTED = ("都有", "只有真的", "只有看到的", "都没有")


def cell_table(rows):
    """只描述的：每一格、每一支，用上的全部编号。"""
    arms, out = settings()[0], {}
    for a, k in CELLS:
        for see in (EXACT, *SEES):
            g, asked = group(rows, a, k, see), many_ids() if see == EXACT else arms[see][3]
            late, c = 0 if see == EXACT else arms[see][0], {"n": len(g)}
            for which in ("grab", "carry"):                         # 账：合爪、张爪那条命令以前
                v = [x[which] for x in g if x[which] is not None]
                known = [y for y in v if y[1] is not None]
                c |= {f"{which} n": len(v), f"{which} mid": half([y[0] for y in v]), f"{which} nine": nine([y[0] for y in v]), f"{which} far": sum(y[0] > FAR_MM for y in v), f"{which} unsplit": len(v) - len(known)}
                c |= {f"{which} {w} {p}": f([y[i] for y in known]) for i, w in ((1, "miss"), (2, "owe")) for p, f in (("mid", half), ("nine", nine))}
                d = [x[f"door {which}"] for x in g if x[f"door {which}"] is not None]
                c |= {f"{which} door": len(d), f"{which} door at": half([y[0] for y in d]), f"{which} leak mid": half([y[2] for y in d]), f"{which} leak nine": nine([y[2] for y in d])} | {f"{which} door {w}": sum(y[1] == w for y in d) for w in gt.WHY_SHUT}
                i = 0 if which == "grab" else 1
                c |= {f"{which} news": half([x["news"][i] for x in g]), f"{which} calm": half([x["calm"][i] for x in g]), f"{which} calm max": max((x["calm"][i] for x in g), default=None)}
            c |= {w: half(have([x[w] for x in g])) for w in ("ledger", "command", "hand")}
            both = [x["sensed"] - x["true"] for x in g if x["true"] and x["sensed"]]
            c |= dict(zip(WHO_LIFTED, (len(both), sum(bool(x["true"]) and not x["sensed"] for x in g), sum(bool(x["sensed"]) and not x["true"] for x in g), sum(not x["true"] and not x["sensed"] for x in g))))
            c |= {"gap same": both.count(late), "gap less": sum(v < late for v in both), "gap more": sum(v > late for v in both), "gap max": max(both, default=None), "gap min": min(both, default=None), "let first": sum(bool(x["true"] and x["sensed"] and x["let"]) and x["let"] < x["sensed"] for x in g)}
            if a != HERE:
                c |= {f"why {w}": sum(x["why"] == w for x in g) for w in gt.WHY_STOP} | {"slid": sum(bool(x["pieces"]) for x in g), "robot": sum(x["robot"] for x in g), "other": sum(x["other"] for x in g), "drift": max(have([x["drift"] for x in g]), default=None)}
            if see != EXACT:
                v = [x["part"] for x in g]
                c |= {"part none": v.count(None), "part mid": half(have(v)), "part min": min(have(v), default=None), "part fed": sum(x["part by"] == "喂的" for x in g), "part book": sum(x["part by"] == "账" for x in g)}
            c |= {f"one {y}": sum(y in x["one"] for x in g) for y in wt.BY_ARM} | {"lifted": sum(x["lift"] is not None for x in g)} | {f"two {y}": sum(y in (x["two"] or ()) for x in g) for y in wt.BY_ARM}
            for w in ("line", "stall", "said"):
                c |= {w: sum(x[w] is not None for x in g), f"{w} won": sum(x[w] is not None and x["success"] for x in g)}
            out[f"{cell_of(a, k)} {see}"] = c | gt.tail(g, asked)
    return out


def response(rows):
    """带方向的响应：每格先把分子、分母各自加起来再除，九格等权 → {哪一支: {格: [l = 0～6], 九格: [...]}}。"""
    out = {}
    for see in SHAKEN:
        c = {}
        for a, k in CELLS:
            v = [x["resp"] for x in group(rows, a, k, see)]
            c[cell_of(a, k)] = [sum(y[0][i] for y in v) / sum(y[1] for y in v) for i in LAGS] if v else None
        full = [c[z] for z in c if c[z] is not None]
        out[see] = c | {"九格": [float(np.mean([v[i] for v in full])) for i in LAGS] if len(full) == len(CELLS) else None}
    return out


def push_table(rows):
    """推的那支：推了几步、进了几次采样、喂的真的变了几次；喂的离真的，照看到的和推的，按真的拿起来过没有分开；说拿着、手动了它却没动的步。"""
    out = {}
    for w, cells in [(cell_of(*c), [c]) for c in CELLS] + [("九格", CELLS)]:
        g = [x for a, k in cells for x in group(rows, a, k, PUSH)]
        c = {"n": len(g), "steps": sum(x["push"][0] for x in g), "fed": sum(x["push"][1] for x in g), "changed": sum(x["push"][2] for x in g), "still": sum(x["push"][6] for x in g), "still n": sum(x["push"][6] > 0 for x in g)}
        for say, v in (("拿起来过", [x["push"] for x in g if x["true"]]), ("没拿起来过", [x["push"] for x in g if not x["true"]])):
            many = sum(y[3] for y in v)
            c |= {f"{say} n": len(v), f"{say} rows": many, f"{say} seen": sum(y[4] for y in v) / many if many else None, f"{say} fwd": sum(y[5] for y in v) / many if many else None}
        out[w] = c
    return out


def met(rows, see, few):
    """一支和准的配好 → {格: [(编号, 这一支, 准)]}。"""
    return {(a, k): [(r["episode"], x, y) for r in rows if r["instr"] == k and (few is None or r["episode"] < few) for x, y in [(r["arms"].get(arm_of(a, see)), r["arms"].get(arm_of(a, EXACT)))] if x and y] for a, k in CELLS}


def report(rows, relearn=()):
    C, X, ok = tests(rows, picks())
    M = {"low": met(rows, "low", None), "high": met(rows, "high", FEW)}
    return {"tests": C, "cross": X, "ok": ok, "main": all(ok[i] for i in MAIN_), "high": all(ok[i] for i in HIGH_), "won": won_table(rows), "cells": cell_table(rows), "resp": response(rows), "push": push_table(rows), "road": {w: gt.road(v) for w, v in M.items()}, "long": {w: gt.leaning(v) for w, v in M.items()}, "relearn": list(relearn)}


def familiar(rows, relearn):
    """拿旧记录对自己的数法 → 同 KNOWN 的样子。relearn：N 原位照 P 重算会重新认的 [指令, 编号]。N 原位的前 STILL 个，rows 里准的用的是 P 的，所以 N 的另带。"""
    won = lambda g: (sum(x["success"] for x in g), len(g))
    return {"P 主要的更新": {cell_of(a, k): won(group(rows, a, k, EXACT)) for a, k in MOVE}, "N 原位": won([r["n here"] for r in rows]), "J 原位照现在": won([x for k in INSTR for x in group(rows, HERE, k, COLD)]), "会重新认的": relearn}


def steps_of(rows):
    """逐局的每一项，另写的脚本要一个一个对上 → {支: […]}。"""
    return {f"{w} #{r['instr']} {r['episode']}": None if x is None else [x["success"], x["bump"]] if w.endswith(COLD) else [x[c] for c in (*BASE_KEYS, *MINE_KEYS)] for r in rows for w, x in r["arms"].items()}


# ======================================================================
# 预测、读法、摊平
# ======================================================================
CANNOT, within = wt.CANNOT, wt.within


def predictions(R):
    """按点估计、不舍入判，区间含两端；连着写的都对才算成立。"""
    ok, d = R["ok"], lambda i: R["tests"][i]["diff"]
    say = lambda *v: CANNOT if any(x is None for x, *_ in v) else "成立" if all(within(*x) if len(x) == 3 else x[0] for x in v) else "不成立"
    num = lambda v: "—" if v is None else format(float(v), "+.2f")
    gate = lambda i, w: f"{num(d(i))}，{w}{'过' if ok[i] else '没过'}"
    tier = f"{num(d('high 九格'))}，高档三关{'都过' if R['high'] else '没全过'}"
    first = lambda who, n, i, w, a, b: [f"{who} {n}", w, gate(i, f"第{i}条"), say((ok[i],), (d(i), a, b))]
    rest = lambda who, hi, five, shake, late: [[f"{who} 4", hi[0], tier, say((not R["high"],), (d("high 九格"), *hi[1:]))], [f"{who} 5", five[0], gate("五", "第五条"), say((not ok["五"],), (d("五"), *five[1:]))], [f"{who} 6", shake[0], num(d("jitter5 九格")), say((d("jitter5 九格"), *shake[1:]))], [f"{who} 7", late[0], num(d("late4 九格")), say((d("late4 九格"), *late[1:]))]]
    return [first("Claude", 1, "一", "第一条过，差在 −2.5～+1.0", "-5/2", 1), first("Claude", 2, "二", "第二条过，差在 −3.0～+1.0", -3, 1), first("Claude", 3, "三", "第三条过，差在 −1.0～+1.5", -1, "3/2"),
            *rest("Claude", ("高档三关没全过，九格总差在 −5.0～−1.0", -5, -1), ("第五条没过，差在 −1.0～+2.5", -1, "5/2"), ("只抖 5 − 准，九格等权，在 −3.0～+0.5", -3, "1/2"), ("只晚 4 − 准，九格等权，在 −3.5～+0.5", "-7/2", "1/2")),
            first("Astra", 1, "一", "第一条过，−2.5～+0.5", "-5/2", "1/2"), first("Astra", 2, "二", "第二条过，−3.5～0", "-7/2", 0), first("Astra", 3, "三", "第三条过，−0.6～+1.3", "-3/5", "13/10"),
            *rest("Astra", ("高档三关没全过，九格总差 −7～−2", -7, -2), ("第五条没过，−1.5～+2", "-3/2", 2), ("只抖 5 − 准，九格 −5～−1", -5, -1), ("只晚 4 − 准，九格 −3～+0.5", -3, "1/2"))]


def reading(R):
    """第 7 节，事先说好怎么读 → [[看到什么, 怎么读]]。"""
    ok, out = R["ok"], []
    if R["main"] and R["high"]:
        out.append(["主判三条过，高档三关也过", "这两个实测的组合都没掉到线外。只写这两个组合，不推“以内”都行。门和开关可以一起商量"])
    if R["main"] and not R["high"]:
        out.append(["主判三条过，高档有没过的", "低档这个组合可以，高档没证明。看只晚、只抖、交互，再定补哪样"])
    if not (ok["一"] and ok["二"]):
        out.append([f"主判{'、'.join(i for i in ('一', '二') if not ok[i])}没过", "P 直接接这样的误差，没证明行。看只晚 2、只抖 2 谁掉得多，再定补晚还是滤波，另行设计"])
    if not ok["三"]:
        out.append(["主判第三条没过", "没证明不多碰倒，不用"])
    return out + [["第五条过", "纯晚 4 步，平均下来推比不推多做成。留着，和抖合起来另行再试"] if ok["五"] else ["第五条没过", "没证明有用，先不加，少一样东西"]]


def numbers(R):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    out = {}

    def put(head, v):
        for k, x in v.items():
            put(f"{head} {k}", x) if isinstance(x, dict) else out.__setitem__(f"{head} {k}", x)
    put("Q", R)
    return wt.tame(out | {f"预测 {w}": v for w, _, _, v in predictions(R)})


# ======================================================================
# 报表
# ======================================================================
def lines(R):
    C, W, Z, out = R["tests"], R["won"], R["cells"], []
    pc = lambda v, f="+.1f": "—" if v is None else format(float(v), f)
    span = lambda c: f"没有区间：{c['empty']} 次重抽有的格一对都没抽到" if c["empty"] else f"{pc(c['lo'])}～{pc(c['hi'])}"
    mm, tick, small = lambda v, f=".1f": "—" if v is None else format(v, f), lambda b: "过" if b else "**没过**", lambda p: format(float(p), ".4f")
    two = lambda x, w, f=".1f": f"{mm(x[f'{w} mid'], f)} / {mm(x[f'{w} nine'], f)}"
    line = lambda c: [c["n"], f"{c['a']} / {c['b']}", pc(c["diff"]), span(c), c["lost"], c["won"]]
    head = ["几对", "前者 / 后者", "差（百分点）", "95% 区间", "后者有、前者没有", "前者有、后者没有"]
    say = {"一": "平时：原位四格，做成", "二": "半路滑开：五格，做成", "三": "碰倒别的：九格，只看末帧", "高一": "平时：原位四格，做成", "高二": "半路滑开：五格，做成", "高三": "碰倒别的：九格，只看末帧", "五": "只晚 4·推 − 只晚 4，九格，做成"}
    gate = lambda ids: hs.table(["", *head, "过线", "判的那一端", ""], [[f"**{i}、{say[i]}**", *line(C[i]), f"{'下界高于' if LINE[i][0] == 'lo' else '上界低于'} {LINE[i][1]:+d}", pc(C[i][LINE[i][0]], "+.3f"), tick(R["ok"][i])] for i in ids])
    out += ["## 主判：低档 − 准", "", f"低档 = 晚 2 步、每个方向抖 2 毫米。三条都过才说：接上低档这样的误差，P 不用改。过没过拿精确分数判，正好碰线算没过。没过线只说没证明，不说更差；碰倒的过了不说安全。**三条合起来：{'都过' if R['main'] else '没有都过'}。**", "", *gate(MAIN_),
            "## 高档三关：高档 − 准", "", f"高档 = 晚 4 步、每个方向抖 5 毫米，前 {FEW} 个。三关都过才算过；不回头救主判。**合起来：{'都过' if R['high'] else '没有都过'}。**九格合起来的总差 {pc(C['high 九格']['diff'])}（{span(C['high 九格'])}）。", "", *gate(HIGH_),
            "## 第五条：随手推有没有用", "", "只管纯晚 4 步、平均下来的好处；不回头救主判。", "", *gate(("五",)), "## 照第 7 节怎么读", "", *hs.table(["看到什么", "怎么读"], reading(R))]
    won = lambda x: f"{x['won']}/{x['n']}"
    out += ["## 做成：每一格", "", f"九格 × 八支，都只用各支都有的前 {FEW} 个；准和低档另有全部编号的。", "", *hs.table(["", *(SAY[s] for s in (EXACT, *SEES)), "准，全部", "低档，全部"], [[name(*c), *(won(W[cell_of(*c)][f"{s} 前"]) for s in (EXACT, *SEES)), won(W[cell_of(*c)][EXACT]), won(W[cell_of(*c)]["low"])] for c in CELLS]),
            "做成的，第几步第一次成立（中位，前几个同上）。", "", *hs.table(["", *(SAY[s] for s in (EXACT, *SEES))], [[name(*c), *(mm(W[cell_of(*c)][f"{s} 前"]["at"], ".0f") for s in (EXACT, *SEES))] for c in CELLS])]
    each = lambda c, cells=CELLS: [[name(*z), *line(c["each"][cell_of(*z)]), small(c["each"][cell_of(*z)]["p"]), small(c["each"][cell_of(*z)]["flip"])] for z in cells if cell_of(*z) in c["each"]]
    full = lambda label, c: [[f"**{label}**", *line(c), "", ""]]
    more = [*head, "McNemar", "翻符号"]
    out += ["## 各支减准，每一格", "", "只描述，没有校正，不当判据。McNemar 是精确检验；翻符号按起点整簇，精确算。", "", "低档，全部编号：", "", *hs.table(["做成", *more], full("原位四格，等权", C["一"]) + each(C["一"]) + full("滑开五格，等权", C["二"]) + each(C["二"])), *hs.table(["末帧碰倒别的", *more], full("九格，等权", C["三"]) + each(C["三"]))]
    out += [f"七支，做成，前 {FEW} 个：", "", *hs.table(["做成", *more], [r for s in SEES for r in full(f"{SAY[s]} − 准，九格等权", C[f"{s} 九格"]) + each(C[f"{s} 九格"])]), f"七支，末帧碰倒别的，前 {FEW} 个：", "", *hs.table(["末帧碰倒别的", *more], [r for s in SEES for r in full(f"{SAY[s]} − 准，九格等权", C[f"{s} 碰倒"]) + each(C[f"{s} 碰倒"])]), "推 − 不推，每一格：", "", *hs.table(["做成", *more], each(C["五"]))]
    X = R["cross"]
    cut = lambda c: f"{pc(c['diff'])}（{span(c)}）"
    out += ["## 晚和抖，谁掉得多", "", f"都用共同的前 {FEW} 个，各减准；交互 = 合起来 − 只晚 − 只抖 + 准，同一次抽的起点。高档拆出来的，不拿去解释低档。", "", *hs.table(["", "", "合起来", "只晚", "只抖", "交互", "交互用了几局"], [[t, w if w != "碰倒" else "碰倒别的，九格", *(cut(C[f"{s} {w}"]) for s in tier), cut(X[f"{t} {w}"]), X[f"{t} {w}"]["n"]] for t, tier in TIERS.items() for w in (*GROUPS, "碰倒")])]
    out += ["## 外面的参照", "", f"**同时换了两样**（看到的带误差，做法也不同），不据此说带误差的重新量有没有用。前 {FEW} 个。", "", *hs.table(["做成", *more], full("滑开五格：高档 − 看真值、只量两次的 N（P 的冻结）", C["外面 滑开"]) + each(C["外面 滑开"]) + full("原位四格：高档 − 看真值、现在的做法（J 的现在）", C["外面 原位"]) + each(C["外面 原位"]))]
    grid = [(c, s, Z[f"{cell_of(*c)} {s}"]) for c in CELLS for s in (EXACT, *SEES)]
    tag = lambda c, s: [name(*c), SAY[s]]
    for which, title, words in (("grab", "去抓：第一次合爪那条命令以前", "合过爪的"), ("carry", "拿着走：真的拿起来以后第一次张爪那条命令以前", "张过爪的")):
        out += [f"## 账，{title}", "", "离账上 = 真的偏差和 S 差多少；没认的 = 真的偏差 − 最后认的；欠着的 = 最后认的 − S。S 是账，不是量出来的手位。单位毫米，中位 / 九成。" + ("" if which == "grab" else "那时中层还没换目标的，没有目的地的已认值，拆不开，单独列几局。"), "",
                *hs.table(["", "", "几局", words, "离账上", f"{FAR_MM:g} 毫米以上的", "没认的", "欠着的", *(["拆不开的"] if which == "carry" else []), "门关过的", "第几步关（中位）", *(f"因为{w}" for w in gt.WHY_SHUT if (w in gt.WHY_SHUT[:2]) == (which == "grab") or w == gt.WHY_SHUT[1]), "关的那一刻漏了"], [[*tag(c, s), x["n"], x[f"{which} n"], two(x, which), x[f"{which} far"], two(x, f"{which} miss"), two(x, f"{which} owe"), *([x["carry unsplit"]] if which == "carry" else []), x[f"{which} door"], mm(x[f"{which} door at"], ".0f"), *(x[f"{which} door {w}"] for w in gt.WHY_SHUT if (w in gt.WHY_SHUT[:2]) == (which == "grab") or w == gt.WHY_SHUT[1]), two(x, f"{which} leak")] for c, s, x in grid])]
    out += ["## 抖到哪儿去了", "", "认了几次、其中没有东西动的（每局，中位；括号里是最多的一局）；去抓那道门关以前，账、实发的命令（命令单位）、手的水平位移，每步变多少（先每局平均，再取中位）。手里有正常的走路，只列着。", "",
            *hs.table(["", "", "去抓：认了", "没动也认了", "拿着走：认了", "没动也认了", "账每步，毫米", "命令每步", "手每步，毫米"], [[*tag(c, s), mm(x["grab news"], ".0f"), f"{mm(x['grab calm'], '.0f')}（{x['grab calm max']}）", mm(x["carry news"], ".0f"), f"{mm(x['carry calm'], '.0f')}（{x['carry calm max']}）", mm(x["ledger"], ".2f"), mm(x["command"], ".3f"), mm(x["hand"], ".2f")] for c, s, x in grid]),
            "带方向的响应：报告里新抽的水平抖，手在后面第 l 步往那边走了几成。固定第 1～4 份报告，只说出发这几步；l = 0 是负对照，手走完那一步报告才到。", "", *hs.table(["", "", *(f"l = {i}" for i in LAGS)], [[SAY[s], "**九格等权**" if z == "九格" else dict((cell_of(*c), name(*c)) for c in CELLS)[z], *(["—"] * len(LAGS) if v is None else (format(y, "+.3f") for y in v))] for s in SHAKEN for z, v in sorted(R["resp"][s].items(), key=lambda y: y[0] != "九格")])]
    out += ["## 拿起来：真的、看到的", "", "差几步 = 看到的 − 真的。先松手才认的 = 真的拿起来以后已经张过爪，中层才认。都留在分母里。", "", *hs.table(["", "", *WHO_LIFTED, "正好晚那几步", "更早", "更晚", "最少～最多", "先松手才认的"], [[*tag(c, s), *(x[w] for w in WHO_LIFTED), x["gap same"], x["gap less"], x["gap more"], f"{x['gap min']}～{x['gap max']}", x["let first"]] for c, s, x in grid]),
            "实际滑了几段、为什么停；滑的时候那样东西碰着什么；两次平移之间自己走掉最多多少。", "", *hs.table(["", "", "滑过的", *gt.WHY_STOP, "碰着机器人", "碰着别的", "自己走掉最多，毫米"], [[*tag(c, s), x["slid"], *(x[f"why {w}"] for w in gt.WHY_STOP), x["robot"], x["other"], mm(x["drift"], ".4f")] for c, s, x in grid if c[0] != HERE])]
    H = R["push"]
    out += ["## 推的那支", "", "推了几步、进了几次采样、喂的真的变了几次；要抓的那样，照看到的、推的各离真的几毫米（三维，世界里，扣账以前；合爪那条执行完，到真的拿起来以后第一次张爪那条以前，每步都算，全部帧合起来平均）；说拿着，手走了 2 毫米以上它却没动的步。", "",
            *hs.table(["", "几局", "推了几步", "进了几次采样", "喂的变了几次", "拿起来过的", "几帧", "照看到的", "推的", "没拿起来过的", "几帧", "照看到的", "推的", "说拿着它却没动：步 / 局"], [[f"**{w}**" if w == "九格" else dict((cell_of(*c), name(*c)) for c in CELLS)[w], x["n"], x["steps"], x["fed"], x["changed"], *(y for p in ("拿起来过", "没拿起来过") for y in (x[f"{p} n"], x[f"{p} rows"], mm(x[f"{p} seen"]), mm(x[f"{p} fwd"]))), f"{x['still']} / {x['still n']}"] for w, x in H.items()])]
    out += ["## 和准的同编号，第几步分开", "", "喂的、账第一次不同的那一步；那以前真的状态、命令、账、喂的都逐位相同（核对第 6 条）。", "", *hs.table(["", "", "从头到尾没有不同的", "第几步（中位）", "最早", "因为喂的", "因为账"], [[*tag(c, s), x["part none"], mm(x["part mid"], ".0f"), x["part min"], x["part fed"], x["part book"]] for c, s, x in grid if s != EXACT])]
    each_ = lambda x, w: f"{x[w]['both']}，+{x[w]['more']}，−{x[w]['less']}" if w in x else "没有记"
    for s, few in (("low", "全部编号"), ("high", f"前 {FEW} 个")):
        D = R["road"][s]
        out += [f"## 路上碰着什么：{SAY[s]}和准配对，{few}", "", "每格三个数：两支都碰过的，这一支多出来的，没有了的（局）。第一段从起步到第一次合爪以前，第二段从拿起来到第一次张爪以前，只配两支都拿起来过的。", "", *hs.table(["第一段", "几对", *wt.BY_ARM], [[name(*c), x["n"], *(each_(x, w) for w in wt.BY_ARM)] for c in CELLS for x in [D[cell_of(*c)]["第一段"]]]),
                *hs.table(["第二段", "几对", "空的：这一支 / 准", "只有这一支拿起来过", "只有准拿起来过", "都没拿起来过", *wt.BY_ARM], [[name(*c), x["n"], f"{x['空的'][0]} / {x['空的'][1]}", x["只有更新拿起来过"], x["只有另一支拿起来过"], x["都没拿起来过"], *(each_(x, w) for w in wt.BY_ARM)] for c in CELLS for x in [D[cell_of(*c)]["第二段"]]]),
                *hs.table(["手里的，第二段", "几对", *(kinds := (*wt.FIXED, wt.OTHER, wt.TARGET, wt.TABLE_))], [[name(*c), x["n"], *("归炉子" if (c[1], w) == (1, wt.TARGET) else each_(x, w) + ("（只有碗）" if w in x and c[1] in (2, 7) else "") for w in kinds)] for c in CELLS for x in [D[cell_of(*c)]["手里的"]]]),
                "两支都碰过同一类的里，连着碰得最久的，每格三局，按两支里较长的那一个排：", "", *hs.table(["", "编号", "哪一段", "碰着", "较长的是", f"{SAY[s]}：几步（从～到）", "准：几步（从～到）", f"{SAY[s]}做成", "准做成"], [[name(*c), e, part, w, {"更新": SAY[s], "另一支": "准"}.get(who, who), *(f"{v[0]}（{v[1]}～{v[2]}）" for v in (p, q)), "做成" if y else "没做成", "做成" if t else "没做成"] for c in CELLS for e, part, w, who, p, q, y, t in R["long"][s][cell_of(*c)]])]
    out += ["## 路上碰着什么：各支几局", "", "手臂和爪子，不配对。分母：第一段是用上的几局，第二段是拿起来过的几局。", "", *hs.table(["", "", "几局", *(f"第一段：{w}" for w in wt.BY_ARM), "拿起来过的", *(f"第二段：{w}" for w in wt.BY_ARM)], [[*tag(c, s), x["n"], *(x[f"one {v}"] for v in wt.BY_ARM), x["lifted"], *(x[f"two {v}"] for v in wt.BY_ARM)] for c, s, x in grid])]
    out += ["## 碰倒别的；目的地自己被推多远", "", "挪了 20 毫米以上，或者歪了 30 度以上。途中 = 任何一帧；回来了 = 途中有、末帧没有。滑掉的那一段已经减掉。", "", *hs.table(["", "", "几局", "末帧", "途中", "回来了", "目的地被推，毫米（中位）", "其中 20 毫米以上"], [[*tag(c, s), x["n"], x["bump"], x["ever"], x["back"], mm(x["pushed mid"]), x["pushed far"] if x["pushed"] else "—"] for c, s, x in grid])]
    out += ["## 持续进展小的，和停滞", "", "停滞有两个数：照真的状态另算的；中层自己真报的，它收到的是看到的。**一抖，中层自带的停滞检测就不报了**，因为它要每样东西 2 秒里动不到 1 厘米，抖出来的范围已经超过；这不等于没有停滞。窗口都是从开局到第一次合爪以后再张爪以前。", "", *hs.table(["", "", "一共几局", "进展小：几局", "后来做成", "停滞，照真的算", "后来做成", "停滞，中层自己报的", "后来做成"], [[*tag(c, s), x["n"], *(x[w] for v in ("line", "stall", "said") for w in (v, f"{v} won"))] for c, s, x in grid])]
    out += ["## 用不上的局、没做成的分四样", "", "五类互相不重，加起来是清单的全部。", "", *hs.table(["", "", *wt.FIVE, *(f"没做成：{x}" for x in st.KINDS), "掉过东西的（做没做成都算）"], [[*tag(c, s), *(x[f"five {y}"] for y in wt.FIVE), *(x[f"kind {y}"] for y in st.KINDS), x["fell"]] for c, s, x in grid])]
    return out + ["## 预测", "", *hs.table(["", "内容", "数", "判定"], predictions(R))]


if __name__ == "__main__":
    from cerebel.evaluation import late_synth
    late_synth.main()
