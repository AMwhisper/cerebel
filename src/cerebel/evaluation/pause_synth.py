"""随时停、随时续 · 合成检查和假批次（设计见 docs/gen2/pause.md 第 6 节第 1 条），不开仿真。

    python -m cerebel.evaluation.pause_synth
真的 PauseMiddle + run_episode + PauseLog 的记法，场景和策略是假的：谓词、爪子、接触照剧本给。
  items()        逐条核对，→ [(名称, 过不过, 说明)]
  fake_record(t) 清单里的一项 → 一个假记录，四支到停点为止照样逐位相同；给核对入口、报表和独立复算脚本走完整条管线用
"""
import copy
import json

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import Config
from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.envs.libero.specs import JOINTS, OBJECTS, SITES
from cerebel.evaluation import pause as pz
from cerebel.evaluation import pause_design as pd
from cerebel.evaluation import pause_stats as pt
from cerebel.evaluation.handoff import Kit
from cerebel.evaluation.redirect_design import GOAL
from cerebel.protocols import EefDelta, StateSpec

SPEC = StateSpec(objects=tuple(OBJECTS), sites=tuple(SITES), joints=tuple(JOINTS), joint_kinds=("slide",) * 3 + ("hinge",))
TEXTS = [f"第 {k} 条" for k in range(pd.INSTRUCTIONS)]
GOALS = [GOAL[1] if k == 1 else [["做成", str(k)]] for k in range(pd.INSTRUCTIONS)]
BODIES = ["world", "table", "robot0_link7", "robot0_right_hand", "gripper0_right_gripper", *pt.LEFT, *pt.RIGHT, "mount0_base", *(f"{o}_main" for o in OBJECTS), "wooden_cabinet_1_cabinet_top", "wooden_cabinet_1_cabinet_middle", "flat_stove_1_button"]
L, R, PALM = pt.LEFT[1], pt.RIGHT[1], "gripper0_right_gripper"


class FakeScene:
    """own(scene) → 自己那条的谓词；other(scene, j) → 别的指令的；grip(x) → 策略在进度 x 时的爪子命令；touch(scene) → [(手的刚体, 别的刚体)]；push(scene) → 这一步另外把手推开多少（米，弧度）。
    t 环境步，x 进度（停着不涨），hold 已经停了几步，since 续做以后第几步。"""
    control_spec, state_spec = LIBERO_OSC_ACTIONS, SPEC

    def __init__(self, k, own, other=None, grip=None, touch=None, push=None, carry=None, settle=10):
        self.k, self.own, self.other, self.grip_of, self.touch, self.push, self.carry = k, own, other or (lambda s, j: False), grip or (lambda x: -1.0), touch or (lambda s: []), push or (lambda s: (np.zeros(3), np.zeros(3))), carry or (lambda s: False)
        self.settle_steps, self.asked = settle, []

    def _state(self):
        return {"obj_pos": self.obj.copy(), "obj_quat": np.tile([0, 0, 0, 1.0], (4, 1)), "site_pos": np.zeros((7, 3)), "fixture_qpos": self.joint.copy(), "eef_pos": self.p.copy(), "eef_quat": self.R.as_quat(), "gripper_qpos": np.array([0.02, -0.02]) * (1 + self.grip[0])}

    def reset(self, init=None, seed=None, fixtures=None):
        self.t, self.x, self.hold, self.since, self.v = 0, 0.0, 0, 0, np.zeros(3)
        self.p, self.R, self.grip = np.array([0.1, 0, 1.0]), Rotation.from_rotvec([0.1, 0, 0]), np.array([1.0, -1.0])
        self.obj, self.joint = np.arange(12.0).reshape(4, 3) / 10, np.zeros(4)
        return self._state()

    def step(self, cmd):
        self.t += 1
        stop = cmd[6] == 0
        self.hold, self.since = self.hold + stop, 0 if stop else self.since + (self.hold > 0)
        dp, dr = self.push(self)
        self.v = 0.03 * np.clip(cmd[:3], -1, 1) + 0.3 * self.v + dp      # 有一点惯性：停住以后还会往前冲
        self.p = self.p + self.v
        self.R = Rotation.from_rotvec(np.clip(cmd[3:6], -1, 1) * 0.4 + dr) * self.R
        self.grip = np.clip(self.grip + np.array([-0.25, 0.25]) * np.sign(cmd[6]), -1, 1)
        self.x += 0 if stop else 1 + 0.8 * np.tanh(4 * cmd[0])
        if self.carry(self):
            self.obj[0] += self.v
        self.contacts = self.touch(self)
        return self._state()

    def check(self, goal):
        self.asked.append((self.t, GOALS.index(goal)))
        if self.t == 0:
            return False
        j = GOALS.index(goal)
        return bool(self.own(self) if j == self.k else self.other(self, j))

    try_check = check


class FakePolicy:
    """动作 = 随机流里取的小数，爪子照剧本。"""

    def __init__(self, scene, n):
        self.scene, self.n, self.calls = scene, n, []

    def predict_action(self, obs, generator=None):
        import torch
        self.calls.append(self.scene.t)
        a = 0.2 * torch.randn((1, self.n, 7), generator=generator)
        a[0, :, -1] = torch.tensor([self.scene.grip_of(self.scene.x + i) for i in range(self.n)])
        return {"action": a}


class SynLog(pz.PauseLog):
    """before_step、after_step 用真的；要读仿真的几项换成假的。"""

    def __init__(self, scene):
        self.scene, self.goal, self.rows = scene, GOAL[1], {}

    def start(self, state):
        self.rows, self.grip0, self.hits = {}, self.scene.grip.copy(), []
        self._state(state)

    def _state(self, state):
        self._add(flat=np.r_[self.scene.t / 20, self.scene.p, self.scene.v, np.zeros(72)], **{f"state_{k}": np.array(v) for k, v in state.items()})

    def after(self, state, pred):
        s = self.scene
        self._add(goal_pos=s.p + s.v, goal_ori=s.R.as_matrix(), gripper_action=s.grip.copy(), pred=bool(pred), pred_obj_pos=s.obj[0].copy(), pred_site_pos=np.zeros(3), pred_site_mat=np.eye(3), cap_q=np.r_[s.p, s.v, s.x], cap_goal_ori=np.eye(3), cap_ee_ori=s.R.as_matrix(), cap_limit=np.zeros((2, 2)))
        self.hits += [(s.t - 1, *sorted((BODIES.index(a), BODIES.index(b)))) for a, b in s.contacts]
        self._state(state)

    def arrays(self, meta):
        T, hit = len(self.rows["pred"]), np.array(sorted(set(self.hits)), np.int64).reshape(-1, 3)
        bowl = np.array([[any(h[0] == t and BODIES.index(f"{pd.BOWL}_main") in h[1:] and BODIES.index(f) in h[1:] for h in self.hits) for f in (L, R)] for t in range(T)], np.uint32).reshape(T, 2) if self.hits else np.zeros((T, 2), np.uint32)
        out = {k: np.array(v) for k, v in self.rows.items()}
        out.update(gripper_action_start=self.grip0, contact_bodies=np.array([L, R]), contact_class=np.array(["finger_l", "finger_r"]), contact_mask=bowl, fixture_names=np.array(["flat_stove_1_main"]), fixture_pos=np.zeros((1, 3)), fixture_quat=np.array([[1.0, 0, 0, 0]]),
                   cap_contact_step=hit[:, 0], cap_contact_body=hit[:, 1:].astype(np.int16), cap_contact_force=np.ones(len(hit)), cap_contact_subs=np.full(len(hit), 25, np.int16), cap_bodies=np.array(BODIES),
                   meta=np.array(json.dumps(dict(meta, object=pd.BOWL, site="flat_stove_1_cook_region", goal=self.goal, n_steps=T, substeps=25, state_objects=list(OBJECTS), state_sites=list(SITES), missing=[]), ensure_ascii=False)))
        return out


def play(scene, arm="A", t=None, seed=0, middle=pz.PauseMiddle, task=None):
    """→ (记录, 策略在哪些环境步之后被调用)。"""
    import torch
    cfg = Config()
    pol = FakePolicy(scene, cfg.n_action_steps)
    kit = Kit(pol, cfg, lambda s: torch.zeros(512), None, dict(zip(TEXTS, GOALS)), {}, LIBERO_OSC_ACTIONS)
    log, task = SynLog(scene), task or {"arm": arm, "instr": scene.k, "seed": seed, "t": t, "episode": 0, "start": 0}
    r = pz.run_pause(scene, kit, task, TEXTS[scene.k], GOALS, None, log=log, middle=middle)
    rec = log.arrays({**task, **r})
    return dict(rec, meta=json.loads(str(rec["meta"]))), pol.calls


def four(make, t, seed=0):
    return {w: play(make(), w, None if w == "A" else t, seed)[0] for w in pd.ARMS}


class Watched(pz.PauseMiddle):
    """每一步之后记下随机流、队列、任务步、计数。"""

    def reset(self, state, seed):
        super().reset(state, seed)
        Watched.seen = []

    def observe(self, state):
        ev = super().observe(state)
        Watched.seen.append((pz.digest(self.gen.get_state().numpy()), len(self.queue), self.instr_step, self.done_count))
        return ev


class Repeat(pz.PauseMiddle):
    """错的停法：重复上一条爪子命令。"""

    def act(self):
        cmd = super().act()
        if self.waiting:
            return EefDelta(dpos=cmd.dpos, drot=cmd.drot, gripper=self.last)
        self.last = float(cmd.vec[6])
        return cmd


def problems(rec):
    bad = pt.self_check(rec)
    return bad or ([f"停住的命令差 {pt.hold_gap(rec)[1]:.1e}"] if rec["meta"]["arm"] in pd.PAUSED and pt.hold_gap(rec)[1] > pt.TOL else [])


def pausing():
    """停和续的接线 → [(名称, [(过不过, 说明)])]"""
    out, U = [], np.zeros((pd.INSTRUCTIONS, pd.EPISODES))
    # 停在一块的开头、中间、最后一步
    c = []
    for t, left in ((17, 7), (20, 4), (24, 0)):
        R4 = four(lambda: FakeScene(5, lambda s: s.x > 60), t)
        U[5, 0] = (t - 0.5) / (R4["A"]["meta"]["first"] - 1)      # 让公式恰好给出 t
        n, bad = pt.group_check(R4, U)
        at = {w: [x["step"] for x in R4[w]["meta"]["samples"]][:5] for w in pd.ARMS}
        want = {"A": [1, 9, 17, 25, 33], "B": [1, 9, 17, 105, 113], "C": [1, 9, 17, t + 81, t + 89], "D": [1, 9, 17, t + 1, t + 9]}
        same = pt.whole(R4["B"], R4["C"])[1] == [], pt.whole(R4["D"], R4["A"])[1] == []
        c.append((not bad and not any(problems(r) for r in R4.values()) and at == want and R4["C"]["meta"]["left"] == left and same == (left == 0, left == 0), f"t = {t}，剩 {left} 个：B 先做完剩下的，C 在第 {t + 81} 步采样，D 在第 {t + 1} 步采样{'；B ≡ C，D ≡ A' if left == 0 else ''}"))
    out.append(("停在一块的开头、中间、最后一步", c))
    # 停的 80 步
    c = []
    sc = FakeScene(5, lambda s: s.x > 60)
    r, calls = play(sc, "C", 20, middle=Watched)
    s = Watched.seen
    c.append((len({x[0] for x in s[19:100]}) == 1 and len({x[2:] for x in s[19:100]}) == 1 and s[100][0] != s[99][0], "停的 80 步随机流、任务步、计数都不变，续做第一步才取随机数"))
    c.append(([a for a in sc.asked if 20 < a[0] <= 100] == [(100, 5)] and not [x for x in calls if 20 <= x < 100], "停的时候不问谓词、不叫策略；停末只问一次自己那条"))
    r2, _ = play(FakeScene(5, lambda s: s.x > 60), "B", 20, middle=Watched)
    c.append(({x[1] for x in Watched.seen[19:100]} == {4}, "B 停的时候手上剩下的动作留着"))
    c.append((r["meta"]["steps"] == r["meta"]["task_steps"] + 80 and (r["held"] > 0).sum() == 80, "停的 80 步只算环境步"))
    out.append(("停的 80 步：不判、不占步数、不取随机数", c))
    # 爪子
    c = []
    half = lambda: FakeScene(5, lambda s: s.x > 60, grip=lambda x: 1.0 if x >= 17 else -1.0)
    r, _ = play(half(), "B", 20)
    g = r["gripper_action"]
    c.append((0 < np.abs(g[19, 0]) < 1 or g[19, 0] == 0, f"停在合到一半：内部目标 {g[19].tolist()}"))
    c.append(((g[20:100] == g[19]).all() and (r["action_cmd"][20:100, 6] == 0).all() and g[-1, 0] == -1 and not problems(r), "80 步内部目标不变，续做以后接着合到底"))
    r, _ = play(half(), "B", 20, middle=Repeat)
    c.append((r["gripper_action"][99, 0] == -1 and any("夹爪" in x for x in problems(r)), "重复上一条爪子命令会一直合到底，核对查得出"))
    from robosuite.models.grippers.panda_gripper import PandaGripper
    real = PandaGripper.__new__(PandaGripper)                       # 真的换算，不建模型
    real.current_action = np.array([0.25, -0.25])
    keep = [real.format_action(np.zeros(1)).copy() for _ in range(80 * 25)]
    c.append(((np.array(keep) == [0.25, -0.25]).all() and real.format_action(np.ones(1))[0] < 0.25, "robosuite 的爪子换算：命令 0，80 步里内部目标不变"))
    out.append(("爪子发 0", c))
    # 停末的谓词
    c = []
    t = 20
    see = lambda f, w="C": play(FakeScene(5, f), w, t)[0]
    r = see(lambda s: s.t >= t + 40)
    c.append((r["meta"]["end_pred"] is True and r["meta"]["first"] == t + 1 and pt.row_of(r)["end"] == pt.END[1] and pt.row_of(r)["success"] and not pt.row_of(r)["strict"], "停末为真、续做第一步还真：算做成，敏感性里算失败"))
    c.append((r["meta"]["ten"] and r["meta"]["task_steps"] == t + 10, "停的时候为真的步不进连续计数：续做满 10 步才算"))
    r = see(lambda s: s.t == t + 80 or s.since >= 12)
    c.append((r["meta"]["end_pred"] is True and r["meta"]["first"] == t + 12 and pt.row_of(r)["end"] == pt.END[2], "停末为真、续做变假、后来救回"))
    r = see(lambda s: s.t == t + 80)
    c.append((r["meta"]["first"] is None and pt.row_of(r)["end"] == pt.END[3] and r["meta"]["task_steps"] == 300 and r["meta"]["steps"] == 380 and not problems(r), "停末为真、续做变假、没救回：失败"))
    r = see(lambda s: t + 30 <= s.t <= t + 60, "B")
    c.append((r["meta"]["end_pred"] is False and r["meta"]["first"] is None and pt.row_of(r)["end"] == pt.END[0], "只在停的中途为真：没有读，不算"))
    out.append(("停末为真、续做变假", c))
    # 上限
    c = []
    R4 = four(lambda: FakeScene(5, lambda s: False), t)
    c.append(([R4[w]["meta"]["steps"] for w in pd.ARMS] == [300, 380, 380, 300] and all(r["meta"]["finish"] == "timeout" and r["meta"]["task_steps"] == 300 and not problems(r) for r in R4.values()), "从没成立：四支都是 300 个任务步，B、C 多 80 个环境步"))
    at = lambda k, w="A": play(FakeScene(5, lambda s: s.t - s.hold >= k), w, None if w == "A" else t)[0]
    c.append((at(300)["meta"]["first"] == 300 and not at(300)["meta"]["ten"] and at(300, "C")["meta"]["first"] == 300 and at(301)["meta"]["first"] is None and at(301, "C")["meta"]["first"] is None, "第 300 个任务步成立算做成，晚一步不算；停过的也一样"))
    c.append((at(291)["meta"]["ten"] and at(291)["meta"]["task_steps"] == 300 and not at(292)["meta"]["ten"] and at(292)["meta"]["success"], "连续 10 步在第 300 步恰好满算，差一步不算；主口径都算"))
    r, _ = play(FakeScene(5, lambda s: 50 <= s.t < 55 or s.t >= 60, other=lambda s, j: j == 2 and s.t == 50 or j == 7 and s.t > 50))
    c.append((r["meta"]["first"] == 50 and r["meta"]["task_steps"] == 69 and r["meta"]["ten"] and r["meta"]["achieved"] == [2, 5] and not problems(r), "首次成立那一刻定死：同时成立的谓词也在那时取；之后照常做到连续 10 步"))
    r, _ = play(FakeScene(5, lambda s: False, settle=950), "C", t)
    c.append((r["meta"]["finish"] == "max_total_steps" and r["meta"]["steps"] == 50 and problems(r), "整回合到上限：结束原因是 max_total_steps，核对不放过"))
    out.append(("用满 300 步、整回合到上限", c))
    # 停住的命令
    c = []
    kick = lambda s: (np.array([0.2, 0, 0]), np.array([0, 0, 1.2])) if s.hold == 1 else (np.zeros(3), np.zeros(3))
    r, _ = play(FakeScene(5, lambda s: s.x > 60, push=kick), "C", t)
    a = r["action_cmd"][t:t + 80]
    c.append((abs(np.linalg.norm(a[1, :3]) - 1) < 1e-12 and abs(np.linalg.norm(a[1, 3:6]) - 1) < 1e-12 and pt.hold_gap(r)[1] < pt.TOL and np.abs(a[-1, :6]).max() < 1e-6, "被推开 20 厘米、70 度：每步最多 5 厘米、0.5 弧度，回到锁住的位姿"))
    c.append((a[0].tolist() == [0.0] * 7 or np.abs(a[0]).max() < 1e-12, "停的第一步还在锁住的位姿上，命令是 0"))
    out.append(("停住的命令", c))
    # 停点的公式
    c = []
    c.append(([pd.stop_step(0.0, 90), pd.stop_step(0.999999, 90), pd.stop_step(0.5, 2), pd.stop_step(0.5, 300)] == [1, 89, 1, 150], "t = 1 + ⌊u × (T − 1)⌋，在 1 到 T − 1 之间"))
    no = 0
    for f in (lambda: pd.stop_step(0.5, 1), lambda: play(FakeScene(5, lambda s: s.t >= 15), "C", 20), lambda: play(FakeScene(5, lambda s: False), "C", None), lambda: play(FakeScene(5, lambda s: False), "A", 20)):
        try:
            f()
        except (ValueError, RuntimeError):
            no += 1
    c.append((no == 4, "T = 1、停点在成立以后、该给停点没给、不该给却给了：都报错"))
    r, _ = play(FakeScene(5, lambda s: s.t >= 5), "C", 20)
    c.append((r["meta"]["steps"] == 14 and problems(r), "还没到停点就收尾了：核对不放过"))
    c.append(((np.array(pd.table()) == np.random.default_rng(pd.U_SEED).random((11, 100))).all(), "存着的随机表和 default_rng(20270101) 逐位相同"))
    out.append(("停点", c))
    return out


def scoring():
    """评分和分类的手算例子。"""
    out, c, z = [], [], np.zeros((pd.INSTRUCTIONS, pd.EPISODES), int)
    Y = z.copy()
    Y[:, ::2] = 1                                                   # 每条做成一半
    X = Y.copy()
    X[3, :pd.EPISODES // 2] = 0                                     # #3 丢掉前一半里的
    X[7, 1] = 1                                                     # #7 救回一个
    q, lost, n = pt.contrast(X, Y), int(Y[3, :pd.EPISODES // 2].sum()), pd.EPISODES
    c.append((abs(q["diff"] - (1 - lost) / (11 * n)) < 1e-15 and (q["lost"], q["won"], q["y"]) == (lost, 1, int(Y.sum())) and q["ratio"] == lost / Y.sum() and q["each"][3]["diff"] == -lost / n, f"丢 {lost} 个、救回 1 个：差 {100 * q['diff']:+.3f} 点"))
    D, pick, start = X - Y, pt.picks(), np.arange(n) % pd.STARTS
    slow = [np.mean([np.mean([D[k, start == s].sum() for s in pick[i, k]]) / (n / pd.STARTS) for k in range(11)]) for i in range(200)]
    tot = np.array([np.bincount(start, D[k], pd.STARTS) for k in range(11)])
    fast = np.mean([tot[k][pick[:200, k]].sum(1) / n for k in range(11)], axis=0)
    c.append((np.allclose(slow, fast, atol=1e-12) and np.allclose(q["ci"], np.quantile(np.mean([tot[k][pick[:, k]].sum(1) / n for k in range(11)], axis=0), [0.025, 0.975]), atol=1e-12), "区间：同一起点的两次一起抽，每条指令内重抽，再等权平均"))
    q = pt.contrast(z, z)
    c.append((q["ratio"] is None and q["diff"] == 0 and q["ci"] == [0, 0], "参照一个都没做成：丢掉的比例不可算"))
    use = np.zeros(z.shape, bool)
    use[:, : pd.STARTS] = True
    q = pt.contrast(X, Y, use=use)
    c.append((q["n"] == 11 * pd.STARTS and q["each"][3]["n"] == pd.STARTS and q["ci"] is not None, "只算一部分编号：分母是这部分的"))
    out.append(("配对差", c))
    c, t = [], 20
    top = "wooden_cabinet_1_cabinet_top"
    shut = lambda x: 1.0 if x > 2 else -1.0
    kinds = ((None, [], "张着没碰", False), (None, [(PALM, top)], "张着碰着", False), (shut, [(L, f"{pd.BOWL}_main"), (R, f"{pd.BOWL}_main")], "合着碰着", False), (shut, [], "合着没碰", False), (lambda x: 1.0 if x >= 17 else -1.0, [(L, top)], "正在开合", False),
             (None, [(L, "table")], "张着没碰", True), (None, [(L, "table"), (L, top)], "张着碰着", False), (None, [("robot0_link7", top), (L, R)], "张着没碰", False))
    got = [pt.stop_of(play(FakeScene(5, lambda s: s.x > 60, grip=g, touch=lambda s, h=h: h), "C", t)[0]) for g, h, _, _ in kinds]
    c.append(([(s["class"], s["table_only"]) for s in got] == [(a, b) for _, _, a, b in kinds], "五类和只碰着桌面的；机器人别的部位、手自己碰自己都不算"))
    both = [(L, f"{pd.BOWL}_main"), (R, f"{pd.BOWL}_main")]
    end = [pt.stop_of(play(FakeScene(5, lambda s: False, grip=shut, touch=lambda s, n=n: both[: 2 if s.hold < 50 else n], carry=lambda s, n=n: s.hold < 50 or n), "C", t)[0])["held"] for n in (2, 1, 0)]
    c.append(([h[0]["after"] for h in end] == ["两指还都碰着", "未知", "手已经不碰它"] and [h[0]["thing"] for h in end] == [pd.BOWL] * 3 and not got[1]["held"], "掉没掉：两指还碰着、只剩一边、都不碰了；没有两指夹着的不算手里有东西"))
    r, _ = play(FakeScene(5, lambda s: s.x > 60, push=lambda s: (np.array([0.012, 0, 0]) if s.hold == 1 else np.zeros(3), np.zeros(3))), "C", t)
    s, P = pt.stop_of(r), r["state_eef_pos"]
    c.append((abs(s["drift"] - 1e3 * max(np.linalg.norm(P[i] - P[t]) for i in range(t, t + 81))) < 1e-9 and s["drift"] > 10 and all(np.linalg.norm(P[i] - P[i - 1]) * 20 < 0.01 for i in range(t + s["still"], t + 81)) and np.linalg.norm(P[t + s["still"] - 1] - P[t + s["still"] - 2]) * 20 >= 0.01, f"手心最远偏 {s['drift']:.1f} 毫米，第 {s['still']} 步起静下来"))
    c.append((pt.others(7) == [pd.BOTTLE, pd.PLATE] and pt.others(9) == [pd.CHEESE, pd.BOTTLE] and len(pt.others(0)) == 4, "旁边不相干的：不含被操作的和垫在下面的"))
    out.append(("停在什么时候、停得怎样", c))
    return out


def faults():
    """故意弄错一处，每一种都要查得出。"""
    t = 20
    base = four(lambda: FakeScene(5, lambda s: s.x > 60), t)
    U = np.zeros((pd.INSTRUCTIONS, pd.EPISODES))
    U[5, 0] = (t - 0.5) / (base["A"]["meta"]["first"] - 1)

    def bad(R4):
        return [x for r in R4.values() for x in problems(r)] + pt.group_check(R4, U)[1]

    def put(w, k, i, v):
        def f(R4):
            R4[w][k][i] = v(R4[w][k][i]) if callable(v) else v
        return f

    def meta(w, k, v):
        def f(R4):
            R4[w]["meta"][k] = v(R4[w]["meta"][k]) if callable(v) else v
        return f

    def noise(R4):
        R4["D"]["meta"]["samples"][3]["noise"] = "0" * 16
    cut = lambda w: lambda R4: R4.update({w: play(FakeScene(5, lambda s: s.x > 60), w, t + 1)[0]})
    tiny = lambda v: np.nextafter(v, np.inf)
    F = {"第 t 步以前的状态": put("B", "state_obj_pos", (t, 0, 0), tiny), "第 t 步以前的命令": put("D", "action_cmd", (3, 0), tiny), "停的时候 B 的状态": put("B", "state_eef_pos", (t + 40, 0), tiny), "停的时候的命令": put("C", "action_cmd", (t + 5, 2), lambda v: v + 1e-6),
         "停的时候爪子命令": put("B", "action_cmd", (t + 5, 6), 1e-3), "停的时候内部目标": put("C", "gripper_action", (t + 79, 0), tiny), "停的时候读了谓词": put("C", "own", t + 5, 0), "任务步": put("C", "task", t + 90, lambda v: v + 1), "停的步数": put("C", "held", t + 79, 0), "谓词": put("A", "own", 30, 1),
         "计数": put("A", "count", 30, 1), "采样的标记": put("B", "sampled", t + 80, True), "B 剩下的动作": put("B", "action_policy", (t + 81, 0), tiny), "首次成立": meta("A", "first", lambda v: v + 1), "做成": meta("D", "success", lambda v: not v), "副口径": meta("C", "ten", lambda v: not v), "停末的谓词": meta("B", "end_pred", lambda v: not v),
         "剩几个": meta("D", "left", 5), "收尾的原因": meta("A", "finish", "timeout"), "同时成立的谓词": meta("C", "achieved", []), "查不了的谓词": meta("C", "unavailable", [2]), "随机流": noise, "C 停点差一步": cut("C"), "D 停点差一步": cut("D"), "手臂记录": put("D", "cap_q", (5, 0), tiny)}
    caught = {}
    for name, f in F.items():
        R4 = copy.deepcopy(base)
        f(R4)
        caught[name] = bool(bad(R4))
    return [("故意弄错一处", [(not bad(base), "没弄错的不报"), (all(caught.values()), f"{sum(caught.values())}/{len(F)} 种查得出" + "".join(f"；漏 {k}" for k, v in caught.items() if not v))])]


def items():
    return [(name, all(bool(ok) for ok, _ in c), "；".join(("" if ok else "**没过** ") + s for ok, s in c)) for name, c in (*pausing(), *scoring(), *faults())]


# ======================================================================
# 假批次
# ======================================================================
def fake_scene(k, e):
    """按 (指令, 回合) 编的剧本：要走多远才成立，半路抓东西，有的停的时候会掉、停末为真、续做变假。都是轨迹的函数，所以四支到停点为止相同。"""
    r = np.random.default_rng([271, k, e])
    need, grab, thing = r.uniform(25, 340 if k in (6, 7, 10) else 200), r.uniform(8, 20), f"{OBJECTS[int(r.integers(4))]}_main"
    slip, late, flick, table, blink = r.random() < 0.08, r.random() < 0.1, r.random() < 0.5, r.random() < 0.1, r.random() < 0.1

    def gone(s):
        return slip and s.hold >= 30

    def own(s):
        if gone(s):
            return False
        near = late and s.hold >= 60 and s.x >= need - 12
        if near and flick and 1 <= s.since <= 3 or blink and need + 3 <= s.x < need + 6:
            return False
        return s.x >= need or near

    def touch(s):
        hold = grab + 4 < s.x < need - 5 and not gone(s)
        return ([(L, thing), (R, thing)] if hold else [(PALM, "wooden_cabinet_1_cabinet_top")] if s.x < 5 else []) + ([(L, "table")] if table else [])
    return FakeScene(k, own, other=lambda s, j: j == (k + 1) % 11 and s.x > need + 1e9, grip=lambda x: 1.0 if grab <= x < need - 5 else -1.0, touch=touch, carry=lambda s: grab + 4 < s.x < need - 5 and not gone(s),
                     push=lambda s: (np.full(3, 0.004 * (1 + k % 3)) if s.hold == 1 else np.zeros(3), np.zeros(3)))


def fake_record(task):
    return play(fake_scene(task["instr"], task["episode"]), seed=task["seed"], task=task)[0]


def main():
    res = items()
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
