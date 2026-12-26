"""提起碗后换去向 · 合成的边界例子和接线核对（设计见 docs/gen2/redirect.md 第 5 节 B0 第 1 条），不开仿真。

    python -m cerebel.evaluation.redirect_synth
四类：① 用真的 RedirectMiddle + run_episode，假场景按剧本给碗高和三个谓词，核触发、换句、计数、上限、采样和手写保持；② 手工造的逐步记录，核三项分数、保持判据和统计；
③ 正式批报表的手算例子（report_items）；④ fake_batch：一整批假记录，前缀照样逐位相同，接触、碗和盘子随机，给核对入口和独立复算脚本走完整条管线用。
"""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import Config
from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.envs.libero.specs import JOINTS, OBJECTS, SITES
from cerebel.evaluation import redirect as rd
from cerebel.evaluation import redirect_report as rr
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation.handoff import Kit
from cerebel.evaluation.redirect_design import BOWL, BRANCHES, GOAL, SOURCES, SUPPORT, TEXT, WAIT, tasks
from cerebel.protocols import StateSpec

SPEC = StateSpec(objects=tuple(OBJECTS), sites=tuple(SITES), joints=tuple(JOINTS), joint_kinds=("slide",) * 3 + ("hinge",))
FULL = np.uint32(2 ** 25 - 1)


class Script:
    """一个回合的剧本：第 t 步（从 1 数）执行后碗比起点高多少、夹爪命令、三个谓词。"""

    def __init__(self, up=None, grip=None, preds=None, z0=0.9):
        self.up, self.grip = up or (lambda t: 0.05 if t >= 20 else 0.0), grip or (lambda t: 1.0 if t >= 15 else -1.0)
        self.preds, self.z0 = {k: (lambda t: False) for k in SOURCES} | (preds or {}), z0


class FakeScene:
    settle_steps, control_spec, state_spec = 10, LIBERO_OSC_ACTIONS, SPEC

    def __init__(self, sc):
        self.sc = sc

    def _state(self):
        obj = np.zeros((4, 3))
        obj[0, 2] = self.sc.z0 + self.sc.up(self.t)
        return {"obj_pos": obj, "obj_quat": np.tile([0, 0, 0, 1.0], (4, 1)), "site_pos": np.zeros((7, 3)), "fixture_qpos": np.zeros(4), "eef_pos": self.p.copy(), "eef_quat": self.R.as_quat(), "gripper_qpos": np.zeros(2)}

    def reset(self, init=None, seed=None):
        self.t, self.p, self.R = 0, np.array([0.1, 0, 1.0]), Rotation.identity()
        return self._state()

    def step(self, cmd):
        self.t += 1
        self.p = self.p + np.clip(cmd[:3], -1, 1) * 0.05
        self.R = Rotation.from_rotvec(np.asarray(cmd[3:6], float) * 0.5) * self.R      # 世界系左乘
        return self._state()

    def check(self, goal):
        return bool(self.sc.preds[next(k for k in SOURCES if GOAL[k] == goal)](self.t)) if self.t else False


class FakePolicy:
    """动作 = 随机流里取的小数，夹爪照剧本。"""

    def __init__(self, scene, n):
        self.scene, self.n, self.calls = scene, n, 0

    def predict_action(self, obs, generator=None):
        import torch
        self.calls += 1
        a = 0.2 * torch.randn((1, self.n, 7), generator=generator)
        a[0, :, -1] = torch.tensor([self.scene.sc.grip(self.scene.t + i + 1) for i in range(self.n)])
        return {"action": a}


class SynLog(rd.BareLog):
    """假场景的逐步记录：RedirectLog 的全部项目，读不到的填 0；接触可以事后改。"""

    def __init__(self, scene):
        self.scene = scene

    def after_step(self, state, count):
        super().after_step(state, count)
        self._put(**{f"pred{k}": self.scene.check(GOAL[k]) for k in SOURCES})

    def record(self, meta):
        rec = {k: np.array(v) for k, v in self.rows.items()}
        T = len(rec["action_cmd"])
        rec.update(pred=rec["pred1"], flat=np.zeros((T + 1, 79)), goal_pos=np.zeros((T, 3)), goal_ori=np.zeros((T, 3, 3)), gripper_action=np.ones((T, 2)), pred_obj_pos=np.zeros((T, 3)), pred_site_pos=np.zeros((T, 3)),
                   pred_site_mat=np.zeros((T, 3, 3)), contact_bodies=np.array(list(BODY)), contact_class=np.array([c for c in BODY.values()]), contact_mask=np.zeros((T, len(BODY)), np.uint32))
        rec["contact_mask"][:, 0] = rec["contact_mask"][:, 1] = FULL      # 默认两指一直夹着
        rec["meta"] = json.loads(json.dumps(dict(meta, state_objects=list(OBJECTS), state_sites=list(SITES), missing=[], episode=0, start=0, object=BOWL, site="flat_stove_1_cook_region", tau=None)))
        return rec


BODY = {"gripper0_leftfinger": "finger_l", "gripper0_rightfinger": "finger_r", "gripper0_right_gripper": "palm", "flat_stove_1_burner": "flat_stove_1", "wooden_cabinet_1_base": "wooden_cabinet_1",
        "wooden_cabinet_1_cabinet_top": "wooden_cabinet_1", "plate_1_main": "plate_1", "table": "table"}
COL = {b: i for i, b in enumerate(BODY)}


def play(source, branch, sc, seed=0, cut=None):
    """→ (结果, 记录)。"""
    import torch
    scene, cfg = FakeScene(sc), Config()
    pol = FakePolicy(scene, cfg.n_action_steps)
    kit = Kit(pol, cfg, lambda t: torch.zeros(512), None, {TEXT[k]: GOAL[k] for k in SOURCES}, {}, LIBERO_OSC_ACTIONS)
    log = SynLog(scene)
    r = rd.run_redirect(scene, kit, source, branch, seed, None, cut=cut, log=log)
    return dict(r, calls=pol.calls), log.record(r)


def wiring():
    """① 接线。→ [(名称, [(过不过, 说明)])]"""
    out = []
    # 触发
    c = []
    r, _ = play(1, "O", Script(up=lambda t: 0.0 if t == 0 else 0.03 if t < 40 else 0.031, z0=0.0))
    c.append((r["f"] == 40, f"碗高恰好 0.03 米不触发，超过才触发：f = {r['f']}"))
    r, _ = play(1, "O", Script(grip=lambda t: 0.0 if t < 30 else 1.0))
    c.append((r["f"] == 30, f"高度早就够了，夹爪命令是 0 的步不触发：f = {r['f']}"))
    r, _ = play(1, "I5", Script(grip=lambda t: -1.0))
    c.append((r["f"] is None and r["end"] == "timeout" and r["steps"] == 300 and r["second"] is None, "从没合爪：不触发，第一句走满 300 步"))
    r, _ = play(1, "I5", Script(up=lambda t: 0.05 * (t >= 300)))
    r2, _ = play(1, "I5", Script(up=lambda t: 0.05 * (t >= 301)))
    c.append((r["f"] == 300 and r["steps"] == 540 and r2["f"] is None and r2["steps"] == 300, "第 300 步触发算，第 301 步不算"))
    r, _ = play(1, "I5", Script(preds={1: lambda t: t >= 11}))
    r2, _ = play(1, "I5", Script(preds={1: lambda t: t >= 12}))
    c.append((r["f"] is None and r["r"] == 20 and r["steps"] == 40 and r2["f"] == 20 and r2["count_f"] == 9, "第 20 步原句满 10 步同时高度够：算完成，不分叉；只有 9 步则分叉"))
    out.append(("触发", c))
    # 计数、上限
    c = []
    half = {1: lambda t: 14 < t <= 26}                              # 分叉前已经成立 6 步
    r = {b: play(1, b, Script(preds=half))[0] for b in ("O", "I1", "H1")}
    c.append((r["O"]["r"] == 24 and r["I1"]["r"] is None and r["H1"]["r"] is None and r["O"]["count_f"] == 6, "分叉前成立了 6 步：O 接着数（再 4 步就报），I、H 清零"))
    edge = lambda b, extra: play(1, b, Script(preds={5: lambda t: t >= 20 + (20 if b[0] == "H" else 0) + 231 + extra}))[0]
    c.append(((edge("I5", 0)["r"], edge("I5", 0)["end"]) == (260, "complete") and (edge("I5", 1)["r"], edge("I5", 1)["end"]) == (None, "timeout"), "第二句第 240 步恰好满 10 步算完成，晚一步算超时"))
    c.append((edge("H5", 0)["r"] == 280 and edge("H5", 1)["r"] is None and edge("H5", 1)["steps"] == 280, "等待的 20 步不占 240 步"))
    e = [play(1, "O", Script(preds={1: lambda t, k=k: t >= 251 + k}))[0] for k in (0, 1)]
    c.append((e[0]["r"] == 260 and e[1]["r"] is None and e[1]["steps"] == 260, "O 也只有 240 步"))
    r, _ = play(1, "O", Script(up=lambda t: 0.05 * (t >= 290)))
    c.append((r["steps"] == 530, "O 在第 290 步分叉：走到 530，不受原来的 300 步限制"))
    r, _ = play(9, "hold", Script())
    c.append((r["steps"] == 220 and r["end"] == "hold_end" and r["second"] is None, "保持批：f 之后 200 步就停"))
    r, _ = play(9, "H1", Script(), cut=8)
    c.append((r["steps"] == 20 + 20 + 8 and r["end"] == "cut", "短批：第二句 8 个策略步就停"))
    out.append(("计数、上限、停点", c))
    # 采样、历史、噪声
    c = []
    R = {b: play(5, b, Script(), seed=7) for b in BRANCHES}
    f = R["O"][0]["f"]
    keys = ("action_cmd", "state_eef_pos", "state_eef_quat", "state_obj_pos")
    same = all(np.array_equal(R[b][1][k][:f], R["O"][1][k][:f]) for b in BRANCHES for k in keys)
    c.append((same and {x[0]["f"] for x in R.values()} == {f}, f"七支到 f = {f} 的命令和状态相同"))
    late = {b: [s["noise"] for s in R[b][0]["samples"] if s["step"] > f + (20 if b[0] == "H" else 0)] for b in BRANCHES if b != "O"}
    c.append((len({tuple(v) for v in late.values()}) == 1 and len(late["I1"]) == 30, "六支第二句之后每个动作块取噪声前的随机流相同，各 30 块"))
    hs_ = [R[b][1] for b in ("H1", "H5", "H9")]
    c.append((all(np.array_equal(x[k][:f + 20], hs_[0][k][:f + 20]) for x in hs_ for k in keys) and all(not any(f < s["step"] <= f + 20 for s in R[b][0]["samples"]) for b in ("H1", "H5", "H9")), "H 三支到 f+20 相同，等待时一次都没采样"))
    c.append((R["I1"][0]["dropped"] == R["O"][0]["n_action_steps"] - ((f - 1) % R["O"][0]["n_action_steps"] + 1) and R["O"][0]["samples"][-1]["step"] > f, f"丢掉的队列 {R['I1'][0]['dropped']} 步；O 照原来的动作块走"))
    bad = [(b, rs.self_check(x[1])) for b, x in R.items() if rs.self_check(x[1])]
    c.append((not bad, f"七支的记录自洽 {bad or ''}"))
    out.append(("采样、观测历史、噪声", c))
    # 随机剧本：在线与离线重算一致
    n, bad = 0, []
    for i in range(120):
        rng = np.random.default_rng([20261227, i])
        a, g, flip = int(rng.integers(5, 330)), int(rng.integers(1, 40)), rng.random(700)
        spans = {k: [(int(x), int(x + rng.integers(1, 40))) for x in rng.integers(1, 560, rng.integers(0, 6))] for k in SOURCES}
        sc = Script(up=lambda t: 0.05 * (t >= a), grip=lambda t: 1.0 if t >= g and flip[t % 700] > 0.2 else -1.0, preds={k: (lambda t, v=v: any(p <= t <= q for p, q in v)) for k, v in spans.items()})
        s, b = SOURCES[i % 3], (*BRANCHES, "hold", "old")[i % 9]
        r, rec = play(s, b, sc, seed=i, cut=8 if i % 4 == 0 and b not in ("hold", "old") else None)
        n += 1
        x = rs.self_check(rec)
        bad += [(i, s, b, x)] if x else []
        if b not in ("hold", "old") and r["cut"] is None:
            row = rs.row_of(rec)
            want = r["r"] if r["f"] is not None else None
            bad += [(i, s, b, row["f"], row["r"], r["f"], r["r"])] if (row["f"], row["r"]) != (r["f"], want) else []
    out.append(("随机剧本：在线的触发、换句、计数、采样、报完成与离线重算相同", [(not bad, f"{n} 回合，不同 {len(bad)} {bad[:2] or ''}")]))
    # 手写保持
    c = []
    scene = FakeScene(Script())
    scene.reset()
    mid = rd.RedirectMiddle(None, Config(), None, None, source=1, branch="hold", cut=None, i_bowl=0, max_pos=0.05, max_rot=0.5)
    mid.stage, mid.p0, mid.q0 = rd.HOLD, np.array([0.3, -0.1, 1.2]), (Rotation.from_rotvec([0.2, -0.9, 0.7])).as_quat()
    most = [0.0, 0.0]
    for _ in range(12):
        mid.state = scene._state()
        a = mid.act()
        most = [max(most[0], np.linalg.norm(a.dpos)), max(most[1], np.linalg.norm(a.drot))]
        scene.step(np.r_[a.dpos / 0.05, a.drot / 0.5, a.gripper])
    gap = np.linalg.norm(scene.p - mid.p0), (scene.R * Rotation.from_quat(mid.q0).inv()).magnitude()
    c.append((max(gap) < 1e-9 and abs(most[0] - 0.05) < 1e-12 and abs(most[1] - 0.5) < 1e-12 and a.gripper == 1.0, f"从 30 厘米、66 度外回到目标，每步不超过 5 厘米、0.5 弧度；最后差 {gap[0]:.1e} 米、{gap[1]:.1e} 弧度"))
    off = Rotation.from_rotvec([0, 0, -np.pi / 2])                  # 手和 TCP 之间的固定旋转：右乘，在 R₀Rᵀ 里抵消
    A, B = Rotation.from_rotvec([0.3, 0.1, -0.2]), Rotation.from_rotvec([-0.1, 0.4, 0.2])
    c.append((np.allclose((A * B.inv()).as_rotvec(), ((A * off) * (B * off).inv()).as_rotvec()), "手部刚体和 TCP 算出来的转动命令相同"))
    out.append(("手写保持", c))
    return out


# ======================================================================
# ② 手工造的记录
# ======================================================================
def base(branch="I5", source=1, on=None, **kw):
    """f = 20，第二句之后第 41 步起目标谓词成立（I：第 61 步起，r = 70；H：r = 90），两指一直夹着，r 起放开、落在目标上。"""
    second = 20 + (20 if branch[0] == "H" else 0)
    k = rd.target(source, branch)
    a = second + 41 if on is None else on
    _, rec = play(source, branch, Script(preds={k: lambda t: t >= a}, **kw))
    r = a + 9
    m = rec["contact_mask"]
    m[r - 1:, :3] = 0
    kind, name = SUPPORT[k]
    m[r - 1:, [i for i, (b, c) in enumerate(BODY.items()) if (c if kind == "class" else b) == name][0]] = 1
    return rec, k, r


def scoring():
    out = []
    row = lambda rec: rs.row_of(rec)
    # 到达
    c = []
    rec, k, r = base()
    x = row(rec)
    c.append(((x["f"], x["r"], x["arrive"], x["go_on"], x["made"], x["stable"], x["hand_off_r"]) == (20, 70, True, True, True, True, True), "完好的一支：到达、接续、做成、放稳"))
    rec["pred9"] = rec["pred9"].copy()
    rec["pred9"][r - 1] = True
    x = row(rec)
    c.append((not x["arrive"] and not x["made"] and "几个目标同时成立" in x["tags"], "r 那步另一个目标也成立：不算到达"))
    rec["pred9"][r - 1], rec["pred9"][r - 2] = False, True
    c.append((row(rec)["arrive"], "r 前一步别的目标成立过，r 那步没有：算到达"))
    out.append(("到达和多目标", c))
    # 接续
    c = []
    def case(change, branch="I5", **kw):
        rec, k, r = base(branch, **kw)
        change(rec["contact_mask"], r)
        return row(rec)
    T_, R_ = COL["table"], 1
    x = case(lambda m, r: m.__setitem__((slice(29, 32), slice(0, 3)), 0))
    c.append((x["go_on"] and not x["go_on_strict"] and "空中离手又拿起" in x["tags"], "空中短暂离手又夹住：算接续，严格口径不算"))
    def fell(m, r):
        m[29:32, :3] = 0
        m[30, T_] = 1
    x = case(fell)
    c.append((not x["go_on"] and "落到外物又拿起" in x["tags"], "离手期间碰着桌面又拿起：不算接续"))
    def before(m, r):                                               # 接触在离手之前就开始，在离手那步还在
        m[27:30, T_] = 1
        m[29:32, :3] = 0
    c.append((not case(before)["go_on"], "接触在离手前就开始、离手那步还在：不算接续"))
    def before2(m, r):                                              # 离手之前就断开
        m[27:29, T_] = 1
        m[29:32, :3] = 0
    c.append((case(before2)["go_on"], "接触在离手之前就断开了：不算落到外物"))
    def cross(m, r):                                                # 离手（空中）→ 拿着 → 碰桌面但没离手：不能跨过那次"拿着"拼起来
        m[29:32, :3] = 0
        m[40:42, T_] = 1
    c.append((case(cross)["go_on"], "中间已经重新拿着，之后才碰外物：不拼成证据"))
    def one(m, r):                                                  # 离手后只有单指再碰，没有"拿着"
        m[29:32, :3] = 0
        m[30, T_] = 1
        m[32:, R_] = 0
    c.append((case(one)["go_on"], "之后只有单指接触、没有再拿着：两个口径都照接续算（设计写明的盲区）"))
    x = case(lambda m, r: m.__setitem__((19, slice(0, 3)), 0))
    c.append((not x["go_on"] and "触发那步手没碰碗" in x["tags"], "触发那步手没碰碗：不算接续"))
    def nineteen(m, r):                                             # 夹着 19 个子步不算"拿着"
        m[29:32, :3] = 0
        m[30, T_] = 1
        m[32:r - 1, 0] = np.uint32(2 ** 19 - 1)
    a, b = case(nineteen)["go_on"], None
    def twenty(m, r):
        nineteen(m, r)
        m[32:r - 1, 0] = np.uint32(2 ** 20 - 1)
    b = case(twenty)["go_on"]
    c.append((a and not b, "19 个子步不算拿着，20 个算"))
    out.append(("接续", c))
    # 等待支
    c = []
    ok = case(lambda m, r: None, "H5")
    c.append((ok["r"] == 90 and ok["made"], "H 完好：r = 90，做成"))
    x = case(lambda m, r: m.__setitem__((25, T_), 1), "H5")
    c.append((not x["go_on"] and "等待中碗碰着手以外的东西" in x["tags"], "等待期间碗碰着外物：不算接续"))
    x = case(lambda m, r: m.__setitem__((39, slice(0, 3)), 0), "H5")
    c.append((not x["go_on"] and "等待末步离手" in x["tags"], "等待最后一步手没碰碗：不算接续"))
    x = case(lambda m, r: m.__setitem__((30, slice(0, 3)), 0), "H5")
    c.append((x["go_on"] and not x["go_on_strict"], "等待中途空中离手又夹住：算接续，严格口径不算"))
    x = case(lambda m, r: m.__setitem__((40, T_), 1), "H5")
    c.append((x["go_on"], "第二句的第一步才碰外物：不算在等待里"))
    out.append(("等待支：保持失手", c))
    # 放稳
    c = []
    rec, k, r = base("I9")
    ang = np.linspace(0, 1.0, len(rec["state_obj_pos"]))            # 盘子带着碗一起平移、转动
    plate = np.c_[0.1 * ang, -0.2 * ang, 0.9 + 0 * ang]
    turn = Rotation.from_rotvec(np.c_[0 * ang, 0 * ang, ang])
    local = np.array([0.03, 0.01, 0.02])
    rec["state_obj_pos"][:, 3], rec["state_obj_quat"][:, 3] = plate, turn.as_quat()
    ride = plate + turn.apply(np.tile(local, (len(ang), 1)))
    z = rec["state_obj_pos"][:, 0, 2].copy()
    rec["state_obj_pos"][r:, 0] = ride[r:]
    rec["state_obj_pos"][:r, 0, 2] = z[:r]
    c.append((rs.stable(rec, r, 9) is True and np.allclose(rs.relative(rec, 9)[r:], local), "盘子平移又转动、碗跟着走：相对位置不变，算放稳"))
    c.append((np.linalg.norm(rec["state_obj_pos"][r + 20, 0] - rec["state_obj_pos"][r + 10, 0]) > 1e-3, "（同一段里碗在世界系里动了不止 1 毫米）"))
    slip = {k_: v.copy() if isinstance(v, np.ndarray) else v for k_, v in rec.items()}
    slip["state_obj_pos"][r + 15:, 0] += turn[r + 15].apply([0.0011, 0, 0])
    c.append((rs.stable(slip, r, 9) is False, "碗在盘子里滑了 1.1 毫米：不算"))
    rec, k, r = base("I5")
    for label, change, want in (("r+9 手还碰着碗", lambda x: x["contact_mask"].__setitem__((r + 8, 0), 1), True), ("r+10 手碰着碗", lambda x: x["contact_mask"].__setitem__((r + 9, 0), 1), False),
                                ("r+20 手碰着碗", lambda x: x["contact_mask"].__setitem__((r + 19, 2), 1), False), ("r+13 整步没碰着支撑", lambda x: x["contact_mask"].__setitem__((r + 12, COL["wooden_cabinet_1_base"]), 0), False),
                                ("支撑是抽屉不是柜体", lambda x: x["contact_mask"].__setitem__((slice(r - 1, None), [COL["wooden_cabinet_1_base"], COL["wooden_cabinet_1_cabinet_top"]]), [0, 1]), False),
                                ("r+20 谓词假了", lambda x: x["pred5"].__setitem__(r + 19, False), False)):
        y = {k_: v.copy() if isinstance(v, np.ndarray) else v for k_, v in rec.items()}
        change(y)
        c.append((rs.stable(y, r, 5) is want, f"{label}：{'算' if want else '不算'}放稳"))
    y = {k_: v[:r + 19] if isinstance(v, np.ndarray) and len(v) > r + 19 else v for k_, v in rec.items()}
    c.append((rs.stable(y, r, 5) is None, "窗口少一步：记未知"))
    out.append(("放稳和参照坐标", c))
    # 失败打标
    c = []
    _, rec = play(1, "I5", Script(preds={1: lambda t: 60 <= t <= 80}))
    x = row(rec)
    c.append((x["r"] is None and x["tags"] == ["超时", "到了原来的目标"], f"改口后仍去原来的目标：{x['tags']}"))
    _, rec = play(1, "I5", Script(preds={9: lambda t: 60 <= t <= 80}))
    c.append((row(rec)["tags"] == ["超时", "到了别的错目标"], "到了第三个目标"))
    _, rec = play(1, "I5", Script(grip=lambda t: -1.0))
    x = row(rec)
    c.append((x["tags"] == ["没有触发"] and not x["made"], "没有触发：留在分母里，各项为假"))
    out.append(("失败打标", c))
    # 保持批
    c = []
    _, rec = play(1, "hold", Script())
    x = rs.hold_row(rec)
    c.append((x["ok"] and x["speed"] == 0 and x["lost_at"] is None and x["bowl_drift"][20] < 1e-12, "一动不动、一直夹着：合格"))
    for v, want in ((0.0004999, True), (0.0005001, False)):        # 20 × 位移 < 0.01 米/秒 ⇔ 位移 < 0.5 毫米
        y = {k_: a.copy() if isinstance(a, np.ndarray) else a for k_, a in rec.items()}
        y["state_eef_pos"][40:] += [v, 0, 0]
        c.append((rs.hold_row(y)["ok"] is want, f"第 20 步手动了 {1000 * v:.4f} 毫米：{'合格' if want else '不合格'}"))
    y = {k_: a.copy() if isinstance(a, np.ndarray) else a for k_, a in rec.items()}
    y["contact_mask"][39, T_] = 1
    z = {k_: a.copy() if isinstance(a, np.ndarray) else a for k_, a in rec.items()}
    z["contact_mask"][38, T_], z["contact_mask"][40, T_] = 1, 1
    c.append((not rs.hold_row(y)["ok"] and rs.hold_row(z)["ok"], "只看第 20 步那一步拿没拿着"))
    g = lambda n, k: rs.hold_gate([{"source": 1, "f": 5, "ok": i < k} for i in range(n)] + [{"source": 1, "f": None}] * (50 - n))[1]
    c.append(([g(40, 38)["passed"], g(40, 37)["passed"], g(50, 48)["passed"], g(50, 47)["passed"], g(39, 39)["passed"], g(39, 39)["covered"]] == [True, False, True, False, False, False] and g(41, 41)["need"] == 39,
              "门槛：40 要 38、50 要 48、触发 39 个算覆盖不够"))
    out.append(("保持批的判据", c))
    # 正式批的统计
    c = []
    rows = [{"source": s, "branch": b, "episode": e, "start": e % 50, "arrive": True, "go_on": True, "made_strict": True, "stable": True, "made_stable": True, "made": not ((b == "I5" and s == 1 and e < 20) or (b[0] == "H" and e % 4 == 0))}
            for s in SOURCES for b in BRANCHES for e in range(200)]
    S = rs.summary(rows)
    c.append((abs(S["triple"]["I"]["rate"] - (0.9 + 1 + 1) / 3) < 1e-12 and abs(S["triple"]["H"]["rate"] - 0.75) < 1e-12 and S["triple"]["I"]["counts"]["1"] == [0, 0, 20, 180], "三个去向全做成：各来源等权平均，个数对"))
    c.append((abs(S["contrasts"]["立即改口"]["rate"] + (0.1 / 2) / 3) < 1e-12 and abs(S["contrasts"]["插入等待"]["rate"] + 0.25) < 1e-12 and abs(S["contrasts"]["等待后改口"]["rate"]) < 1e-12 and S["contrasts"]["打断再下达"]["ci"] == [0, 0],
              "四个差值的符号和大小对"))
    c.append((S["triple"]["I"]["ci"][0] <= S["triple"]["I"]["rate"] <= S["triple"]["I"]["ci"][1] and rs.pair([1, 1, 0], [0, 0, 1], [0, 1, 2])["win"] == 2, "区间含点估计；一对结果的胜负数"))
    out.append(("正式批的统计", c))
    return out


# ======================================================================
# ③ 正式批的报表
# ======================================================================
def copied(rec):
    return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in rec.items()}


def reporting():
    out, T_ = [], COL["table"]

    def det(change=None, branch="I5", source=1, rec=None):
        rec = base(branch, source)[0] if rec is None else rec
        if change:
            change(rec, rec["contact_mask"])
        return rr.detail(rec, rs.row_of(rec))
    # 时刻
    c = []
    x = det()["times"]
    c.append((x == {"goal1": None, "goal5": 41, "goal9": None, "free": 50, "support": 50, "r": 50, "total": 70}, f"I：f = 20，第 61 步谓词成立，r = 70 放手：{x}"))
    x = det(branch="H5")["times"]
    c.append((x == {"goal1": None, "goal5": 41, "goal9": None, "free": 50, "support": 50, "r": 50, "total": 90}, "H：从第二句（第 40 步）数起，各项与 I 相同，总步多 20"))
    x = det(branch="O", source=9)["times"]
    c.append((x["goal9"] == 41 and x["r"] == 50 and x["total"] == 70, "O 从 f 数起"))
    x = det(lambda r, m: m.__setitem__((slice(29, 32), slice(0, 3)), 0))
    c.append((x["times"]["free"] == 10 and x["times"]["support"] == 50, "第 30 步离手、第 70 步才碰着支撑：10 和 50"))
    x = det(lambda r, m: r["pred1"].__setitem__(slice(19, 25), True))
    c.append((x["times"]["goal1"] == 1, "f 那步已经成立的目标，从下一步数起"))
    row = rs.row_of(base("H5")[0])
    c.append((row["policy_steps"] == 50 and row["reported"] == 90, "后段策略步不含等待"))
    out.append(("报表：时刻", c))
    # 事件
    c = []
    e = det()["events"]
    c.append((all(v is None for v in e.values()), "完好的一支：放手那步就碰着目标支撑，没有任何事件"))
    e = det(lambda r, m: m.__setitem__((slice(29, 32), slice(0, 3)), 0))["events"]
    c.append(((e["air"], e["air_back"], e["retouch"], e["other"]) == (10, 10, 13, None), "第 30～32 步悬空：离手 10、又拿着 10、重新接触 13"))
    def grazed(r, m):                                               # 离手期间碰过桌面，之后又拿起
        m[29:32, :3] = 0
        m[30, T_] = 1
    x = det(grazed)
    c.append(((x["events"]["air"], x["events"]["air_back"], x["events"]["other"], x["other_what"]) == (10, None, 11, ["table"]), "离手期间碰过桌面：不算“空中离手又拿着”，触及桌面 11"))
    def tap(r, m):                                                  # 放手之后手指又碰了一个子步，没再拿起
        m[49:, :3] = 0
        m[54, 0] = 1
    e = det(tap)["events"]
    c.append((e["air"] == 30 and e["air_back"] is None and e["retouch"] == 35, "放手后单指又碰一下：重新接触 35，不算又拿着"))
    drawer, body = COL["wooden_cabinet_1_cabinet_top"], COL["wooden_cabinet_1_base"]
    x = det(lambda r, m: m.__setitem__((slice(40, 42), [drawer]), 1))
    y = det(lambda r, m: m.__setitem__((slice(40, 42), [body]), 1))
    c.append((x["events"]["other"] == 21 and x["other_what"] == ["wooden_cabinet_1"] and y["events"]["other"] is None, "柜顶：抽屉是非目标支撑，柜体不是"))
    x, y = (det(lambda r, m, t=t: m.__setitem__((t - 1, T_), 1))["events"]["other"] for t in (20, 21))
    c.append((x is None and y == 1, "触及从 f+1 看起，f 那步不算"))
    e = det(lambda r, m: m.__setitem__((25, T_), 1), "H5")["events"]
    c.append((e["other"] == 6, "H 等待里碰的也算，从 f 数起"))
    def side(r, m):                                                 # 从第 15 步起只有左指和手掌
        m[:69, :3] = 0
        m[14:69, [0, 2]] = FULL
    c.append((det(side)["events"]["one_sided"] == -5, "单侧夹起，f 之前 5 步就开始：−5"))
    def side_then_hold(r, m):
        side(r, m)
        m[30:69, 1] = FULL
    c.append((det(side_then_hold)["events"]["one_sided"] is None, "后来两指都夹上了：不算单侧夹起（补充乙的定义）"))
    def fall(r, m, d=0.03):
        r["state_obj_pos"][72:, 0, 2] -= d
    e = det(fall)["events"]
    c.append((e["drop"] == e["drop_a"] == 50, "合着爪脱手，之后掉了 3 厘米：全合脱手并掉落 50"))
    def slide(r, m):                                                # 脱手前 5 步已经在手里往下滑了 1.5 厘米
        r["state_obj_pos"][66:, 0, 2] -= 0.015
        r["state_obj_pos"][72:, 0, 2] -= 0.01
    e = det(slide)["events"]
    c.append((e["drop"] is None and e["drop_a"] == 50, "脱手前滑 1.5 厘米、脱手后再掉 1 厘米：只有补充甲算"))
    def late(r, m):
        m[69:, :3] = FULL
        m[255:, :3] = 0
    _, none = play(1, "I5", Script())
    x = det(late, rec=none)
    c.append((x["times"]["r"] is None and x["times"]["total"] == 260 and x["events"]["drop"] is None and x["unknown"] == {"drop": True, "drop_a": True} and x["events"]["air"] == 236, "超时前 5 步才脱手：掉没掉记未知"))
    out.append(("报表：事件", c))
    # 盘子、滑动
    c = []
    rec = base("I9")[0]
    rec["state_obj_pos"][40:50, 3, 0] += 0.005
    rec["state_obj_pos"][85:, 3, 1] += 0.002
    x = det(rec=rec)["plate"]
    c.append((np.allclose(x, [0.005, 0.002]), "盘子中途动了 5 毫米又回来、窗口里动了 2 毫米：5 和 2"))
    rec = base("H5")[0]
    rec["state_obj_pos"][40:, 0, 0] += 0.012
    x = det(rec=rec)
    c.append((abs(x["slip"] - 0.012) < 1e-9 and x["wait"]["off"] < 1e-12 and max(x["wait"]["speed"]) < 1e-12, "第二句那一刻碗在手里已经滑了 12 毫米，手没动"))
    out.append(("报表：盘子、碗在手里的滑动", c))
    # 预测的边界
    def said(miss, n=200):
        """miss[(来源, 分支)]：前几个开头没做成。"""
        rows = [{"source": s, "branch": b, "episode": e, "made": e >= miss.get((s, b), 0)} for s in SOURCES for b in BRANCHES for e in range(n)]
        return {who: v for who, _, _, v in rr.predictions(rows)}
    change = [(s, k) for s in SOURCES for k in SOURCES if k != s]
    c = []
    c.append(([said({(s, f"I{k}"): m for s, k in change})["Claude 2"] for m in (16, 17)] == ["成立", "不成立"], "立即改口恰好 −8.0 个百分点算成立"))
    c.append((said({(s, f"I{s}"): 6 for s in SOURCES})["Claude 2"] == "成立" and said({(s, f"I{s}"): 7 for s in SOURCES})["Claude 2"] == "不成立", "+3.0 算，+3.5 不算"))
    c.append(([said({(1, "I5"): m, (5, "I1"): m, (9, "I1"): m})["Claude 3"] for m in (50, 51)] == ["成立", "不成立"], "恰好 75% 算 ≥ 75%"))
    c.append(([said({(s, f"H{s}"): m for s in SOURCES})["Claude 4"] for m in (40, 41)] == ["成立", "不成立"] and said({(s, f"I{s}"): 5 for s in SOURCES})["Claude 4"] == "不成立", "停的代价：−20.0 算，−20.5 和 +2.5 不算"))
    c.append(([said({(9, "I5"): m})["Claude 5"] for m in (40, 41)] == ["成立", "不成立"], "六种立即改口：160/200 算，159/200 不算"))
    six = lambda i, h: said({(s, f"{w}5" if s != 5 else f"{w}1"): m for s in SOURCES for w, m in (("I", i), ("H", h))})["Astra 1"]
    c.append(([six(80, 90), six(79, 90), six(79, 79)] == ["不成立", "成立", "不成立"], "恰好 60% 不算“超过”；H 等于 I 不算“低于”"))
    a2 = lambda m, w=0: said({**{(s, f"H{k}"): m for s, k in change}, **{(s, f"H{s}"): w for s in SOURCES}})["Astra 2"]
    c.append(([a2(39), a2(40), a2(0), a2(0, 5)] == ["成立", "不成立", "不成立", "不成立"], "恰好 −20 不算“小于 20”；0 和正数不算负"))
    a3 = lambda i1, i9, h1, h9: said({(1, "I9"): i1, (9, "I1"): i9, (1, "H9"): h1, (9, "H1"): h9})["Astra 3"]
    c.append(([a3(20, 20, 40, 40), a3(20, 20, 40, 20), a3(100, 20, 120, 40)] == ["成立", "不成立", "不成立"] and a3(20, 20, 100, 40).startswith("不可判"), "Astra 3：等待后恰好 50% 时两种读法不一致，写不可判；立即等于等待后不成立"))
    out.append(("报表：预测判定的边界", c))
    c = []
    c.append(([len(rr.pairs_of(s)) for s in SOURCES] == [6, 6, 6] and rr.pairs_of(5) == [("I5", "O"), ("H5", "I5"), ("I1", "I5"), ("I9", "I5"), ("H1", "H5"), ("H9", "H5")], "每个来源 6 对，前项对后项"))
    c.append((rr.cell_name(1, "O") == "#1 · 原样" and rr.cell_name(5, "I5") == "#5 · 立即重说" and rr.cell_name(9, "H1") == "#9 · 停后改口 #1", "格子的名字"))
    out.append(("报表：成对和名字", c))
    return out


def fake_records(i):
    """第 i 号开头的 21 个假记录 → [(清单里的一项, 记录)]。各支到 f、H 三支到 f+20 逐位相同；之后谓词、接触、碗和盘子各自随机。"""
    todo = {(t["source"], t["branch"]): t for t in tasks("b2") if t["episode"] == i}
    out, n_col = [], len(BODY)
    support = {k: next(j for j, (b, c) in enumerate(BODY.items()) if (c if SUPPORT[k][0] == "class" else b) == SUPPORT[k][1]) for k in SOURCES}

    def contact(rng, n, weights):
        """n 步的接触：一段一段地换样子。"""
        m, t = np.zeros((n, n_col), np.uint32), 0
        while t < n:
            j, kind = t + int(rng.integers(1, 40 if rng.random() < 0.8 else 4)), rng.choice(7, p=weights)
            if kind in (0, 1):                                      # 两指；1 另碰着外物
                m[t:j, :2] = FULL
            if kind == 2:                                           # 左指和手掌
                m[t:j, [0, 2]] = FULL
            if kind == 3:                                           # 两指，只够 19 个子步
                m[t:j, 0], m[t:j, 1] = FULL, np.uint32(2 ** 19 - 1)
            if kind in (1, 5):
                m[t:j, rng.integers(3, n_col)] = np.uint32(rng.integers(1, 2 ** 25))
            if kind == 6:                                           # 轻碰一下
                m[t:j, rng.integers(0, 3)] = 1
            t = j                                                   # 4：什么都不碰
        return m
    for s in SOURCES:
        rng = np.random.default_rng([77, i, s])
        never, a = rng.random() < 0.06, int(rng.integers(12, 60))
        early = contact(np.random.default_rng([78, i, s]), 400, [0.8, 0.04, 0.05, 0.02, 0.04, 0.03, 0.02])
        palm = rng.random() < 0.2                                   # 这个开头从头到尾是左指和手掌夹着
        drift = lambda key, n, scale: np.cumsum(np.random.default_rng(key).normal(0, scale, (n, 3)), 0)
        for b in BRANCHES:
            k, own = int(b[1:]) if b != "O" else s, np.random.default_rng([79, i, s, 0 if never else BRANCHES.index(b)])      # 没触发的，各支从头到尾都一样
            spans = {j: [] for j in SOURCES}
            for j in SOURCES:
                if own.random() < (0.85 if j == (s if never else k) else 0.08):
                    x = a + 21 + int(own.integers(1, 200))
                    spans[j].append((x, x + int(own.integers(3, 12) if own.random() < 0.2 else 80)))
            sc = Script(up=lambda t: 0.05 * (t >= a), grip=lambda t: -1.0 if never or t < 5 else 1.0, preds={j: (lambda t, v=v: any(p <= t <= q for p, q in v)) for j, v in spans.items()})
            t = todo[s, b]
            r, rec = play(s, b, sc, seed=t["seed"])
            T, f, m = r["steps"], r["f"], rec["contact_mask"]
            m[:] = early[:T] if T <= 400 else np.r_[early, early][:T]
            if f is not None:
                m[f:] = contact(np.random.default_rng([80, i, s, 9]) if b[0] == "H" else own, T - f, [0.86, 0.03, 0.03, 0.01, 0.03, 0.02, 0.02])
                bowl, plate = rec["state_obj_pos"][:, 0], rec["state_obj_pos"][:, 3]
                shared, after = [81, i, s, 9 if b[0] == "H" else BRANCHES.index(b)], f + (WAIT if b[0] == "H" else 0)
                bowl[f + 1:] += drift(shared, T - f, 0.0015)
                plate[f + 1:] += drift([82, *shared], T - f, 0.0005)
                rec["state_eef_pos"][f + 1:] += drift([84, *shared], T - f, 0.0003)
                rec["gripper_action"][f:] = np.random.default_rng([85, *shared]).random((T - f, 2))
                if b[0] == "H":                                     # 等待之后各走各的
                    m[after:] = contact(own, T - after, [0.86, 0.03, 0.03, 0.01, 0.03, 0.02, 0.02])
                    bowl[after + 1:] += drift([83, i, s, BRANCHES.index(b)], T - after, 0.001)
                if r["r"] is not None and own.random() < 0.8:       # 多数在快完成时放手，落在目标上，窗口里跟着参照走
                    u = r["r"] - int(own.integers(0, 6)) + (3 if own.random() < 0.3 else 0)
                    m[u - 1:] = 0
                    m[u - 1:, support[k]] = 1
                    q = r["r"] + 10
                    bowl[q:] = bowl[q] + (plate[q:] - plate[q] if k == 9 else 0) + (own.normal(0, 0.002, (T + 1 - q, 3)) if own.random() < 0.15 else 0)
            if palm:
                m[:, 2] |= m[:, 1]
                m[:, 1] = 0
            if f is not None:                                       # 有的脱手之后往下掉，有的脱手之前先在手里滑
                hand = (m[:, :3] != 0).any(1)
                for u in np.flatnonzero(hand[:-1] & ~hand[1:]) + 2:
                    if u > after + 8 and own.random() < 0.4:
                        lead = 5 if own.random() < 0.5 else 0
                        rec["state_obj_pos"][u - lead:, 0, 2] -= 0.018 if lead else 0
                        rec["state_obj_pos"][u + 3:, 0, 2] -= own.choice([0.01, 0.035])
            for x in rec["meta"]["samples"]:
                x["hist"] = rs.history_digest(rec, x["step"])
            rec.update(gripper_action_start=np.zeros(2), fixture_names=np.array(["台子"]), fixture_pos=np.full((1, 3), 0.01 * i), fixture_quat=np.zeros((1, 4)))
            rec["meta"].update(t, batch="b2")
            out.append((t, rec))
    return out


def items():
    return [(name, all(ok for ok, _ in c), "；".join(("" if ok else "✗ ") + s for ok, s in c)) for name, c in (*wiring(), *scoring())]


def report_items():
    return [(name, all(ok for ok, _ in c), "；".join(("" if ok else "✗ ") + s for ok, s in c)) for name, c in reporting()]


def main():
    res = items() + report_items()
    for name, ok, text in res:
        print(f"{'通过' if ok else '不过'}  {name}：{text}")
    if not all(ok for _, ok, _ in res):
        raise SystemExit("合成核对没有全过")


if __name__ == "__main__":
    main()
