"""拿起、停住、等我说放哪儿 · 第一关的合成检查（设计见 docs/gen2/pick_wait.md 第 4 节）和给报表用的假批次，不开仿真。

    python -m cerebel.evaluation.pickwait_synth
用真的 HoldMiddle、SlotMiddle、移位器、卡片和运行循环；假场景按剧本给碗高、两指开度和四个谓词，手照命令走，策略发的是随机流里取的小数。
每个回合都另用 pickwait_stats.self_check 从逐步的数组重算一遍。
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import Config
from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.envs.libero.specs import OBJECTS, SITES
from cerebel.evaluation import pickwait as pw
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_stats as ps
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation.handoff import Kit
from cerebel.evaluation.redirect import BareLog
from cerebel.evaluation.redirect_design import BOWL, GOAL, NAMES, SOURCES, SUPPORT, TEXT
from cerebel.evaluation.redirect_synth import BODY, COL, FULL, SPEC
from cerebel.runtime.cards import ANY, CardError, CardStore, from_form, slot_form
from cerebel.runtime.skills import SkillMiddle, run_skill_episode
from cerebel.upper.phrases import PhraseBook
from cerebel.upper.waiting import WaitPlanner

F0 = 20                                                             # 默认剧本的触发步
# 两个反例（B2，#9 的 198 号和 #1 的 37 号）：触发那步起 21 个状态的开度和碗高增量，毫米
CASE_198 = ([5.1, 4.9, 4.8, 4.8, 4.7, 3.8, 3.0, 2.6, 2.3, 2.2, 2.1, 2.0, 1.9, 1.8, 1.8, 1.7, 1.6, 1.5, 1.5, 1.4, 1.3], [40.1, 46.1, 47.4, 47.3, 46.6, 32.3, 23.4, 17.2, 14.5, 12.7, 10.5, 7.9, 4.9, 1.3, 0, 0, 0, 0, 0, 0, 0])
CASE_37 = ([19.0, 18.9, 18.8, 18.7, 18.4, 14.8, 9.3, 6.9, 5.7, 5.1, 5.0, 4.9, 4.9, 4.9, 4.9, 4.9, 4.9, 4.9, 4.9, 4.9, 4.9], [35.0, 39.5, 40.3, 40.0, 38.3, 32.2, 7.1, 0, 0, 0, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2, 0.3, 0.3, 0.3, 0.3, 0.3])


class Script:
    """第 t 步（从 1 数）执行后碗比起点高多少、两指开度、四个谓词；策略给第 t 步的夹爪命令。"""

    def __init__(self, up=None, wide=None, grip=None, preds=None, z0=0.9):
        self.up, self.wide, self.grip = up or (lambda t: 0.05 if t >= F0 else 0.0), wide or (lambda t: 0.01), grip or (lambda t: 1.0 if t >= 15 else -1.0)
        self.preds, self.z0 = {k: (lambda t: False) for k in (*SOURCES, 8)} | (preds or {}), z0


class World:
    settle_steps, control_spec, state_spec = 10, LIBERO_OSC_ACTIONS, SPEC

    def __init__(self, sc):
        self.sc, self.cmds = sc, []

    def _state(self):
        obj, w = np.zeros((4, 3)), self.sc.wide(self.t)
        obj[0, 2] = self.sc.z0 + self.sc.up(self.t)
        return {"obj_pos": obj, "obj_quat": np.tile([0, 0, 0, 1.0], (4, 1)), "site_pos": np.zeros((7, 3)), "fixture_qpos": np.zeros(4), "eef_pos": self.p.copy(), "eef_quat": self.R.as_quat(), "gripper_qpos": np.array([w / 2, w / 2 - w])}

    def reset(self, init=None, seed=None):
        self.t, self.p, self.R, self.cmds = 0, np.array([0.1, 0, 1.0]), Rotation.identity(), []
        return self._state()

    def step(self, cmd):
        self.t += 1
        self.cmds.append(np.array(cmd))
        self.p = self.p + np.clip(cmd[:3], -1, 1) * 0.05
        self.R = Rotation.from_rotvec(np.asarray(cmd[3:6], float) * 0.5) * self.R      # 世界系左乘
        return self._state()

    def check(self, goal):
        k = 8 if goal == pd.STOVE_GOAL else next(k for k in SOURCES if GOAL[k] == goal)
        return bool(self.sc.preds[k](self.t)) if self.t else False


class Policy:
    def __init__(self, world, n):
        self.world, self.n, self.calls = world, n, []

    def predict_action(self, obs, generator=None):
        import torch
        self.calls.append(self.world.t)
        a = 0.2 * torch.randn((1, self.n, 7), generator=generator)
        a[0, :, -1] = torch.tensor([self.world.sc.grip(self.world.t + i + 1) for i in range(self.n)])
        return {"action": a}


class SynLog(BareLog):
    """假场景的逐步记录：PickLog 的全部项目，读不到的填 0；接触默认两指一直夹着，可以事后改。"""

    def __init__(self, world):
        self.world = world

    def before_step(self, now, action, cmd):
        self._put(action_policy=action if action is not None else np.full(7, np.nan, np.float32), action_cmd=np.array(cmd, dtype=np.float64), **{k: np.int8(now[k]) for k in ("stage", "hold", "phase", "instr")}, sampled=bool(now["sampled"]))

    def after_step(self, state, count):
        super().after_step(state, count)
        self._put(**{f"pred{k}": self.world.check(GOAL[k]) for k in SOURCES}, pred_stove=self.world.check(pd.STOVE_GOAL))

    def record(self, meta):
        rec = {k: np.array(v) for k, v in self.rows.items()}
        T, n = len(rec["action_cmd"]), len(BODY)
        rec.update(pred=rec["pred1"], flat=np.zeros((T + 1, 79)), goal_pos=np.zeros((T, 3)), goal_ori=np.zeros((T, 3, 3)), gripper_action=np.ones((T, 2)), pred_obj_pos=np.zeros((T, 3)), pred_site_pos=np.zeros((T, 3)), pred_site_mat=np.zeros((T, 3, 3)),
                   contact_bodies=np.array(list(BODY)), contact_class=np.array(list(BODY.values())), contact_mask=np.zeros((T, n), np.uint32), gripper_action_start=np.zeros(2), fixture_names=np.array(["台子"]), fixture_pos=np.zeros((1, 3)), fixture_quat=np.zeros((1, 4)))
        rec["contact_mask"][:, 0] = rec["contact_mask"][:, 1] = FULL
        rec["meta"] = json.loads(json.dumps(dict(meta, state_objects=list(OBJECTS), state_sites=list(SITES), missing=[], object=BOWL, site="flat_stove_1_cook_region", tau=None)))
        return rec


FAR = {t: {"pos_mean": [0.1 + 0.3 * (i + 1), 0.1, 1.1], "rms_radius": 0.01, "quat_mean_xyzw": [0, 0, np.sin(0.3), np.cos(0.3)]} for i, t in enumerate((*TEXT.values(), pd.STOVE))}      # 四条指令的起始区域都离得远：只要查了就会移位


def kit_of(world):
    import torch
    cfg = Config()
    pol = Policy(world, cfg.n_action_steps)
    return Kit(pol, cfg, lambda t: torch.zeros(512), None, {**{TEXT[k]: GOAL[k] for k in SOURCES}, pd.STOVE: pd.STOVE_GOAL}, FAR, LIBERO_OSC_ACTIONS)


def task_of(carrier="stove", wait=80, target=5, seed=0, then=None, tail=None, card=False):
    then = ([] if card or wait != 80 else [pd.STOVE]) if then is None else then
    return {"group": "syn", "carrier": carrier, "wait": wait, "target": target, "episode": 0, "start": 0, "seed": seed, "scene": 1, "then": [pd.STOVE] if card else then, "tail": tail or (20 if then or card else 60), "card": card, "file": "x"}


def play(sc, task=None, memory=None, **kw):
    """→ (结果, 记录, 假场景)。"""
    task, world = task or task_of(card=memory is not None, **kw), World(sc)
    log = SynLog(world)
    kit = kit_of(world)
    r = pw.run_pickwait(world, kit, task, None, log, memory)
    return dict(r, calls=kit.policy.calls), log.record(dict(task, **r)), world


def teach(root):
    """按设计稿里的样子教一张卡片和一个口令。"""
    book = PhraseBook(root / "upper.json")
    book.teach(pd.PHRASE, pd.SKILL)
    book.save()
    CardStore(root / "cards").save(slot_form(pd.SKILL, (pd.PICK, "拿起碗，拿稳就停住"), (pd.QUESTION, pd.OPTIONS), "放到你说的地方", [(pd.STOVE, "打开炉子")], (TEXT[1], "放到炉子")))
    return root / "upper.json", root / "cards"


def talk(memory, answers, sc=None, first=None, tail=20):
    """照卡片做，回话随便给：[(从停住算起第几步, 说什么)]。→ (结果, 执行器, 假场景)。"""
    from cerebel.control import ControlAdapter
    from cerebel.runtime import Repositioner, StallDetector
    world = World(sc or Script(preds={k: (lambda t: t > 60) for k in (5, 8)}))
    kit = kit_of(world)
    inner = pw.Recorded(kit.policy, kit.cfg, kit.encode, lambda t: world.check(kit.goals[t]), stall=StallDetector(), start_regions=FAR, repositioner=Repositioner(), done_hold=10, pick=pd.PICK, carrier="?", i_obj=0, places=TEXT.values(), max_pos=0.05, max_rot=0.5)
    mid, adapter = pw.SlotMiddle(inner, CardStore(memory[1]), kit.goals), ControlAdapter(kit.action_spec, world.control_spec)
    planner = WaitPlanner(PhraseBook(memory[0]).lookup(first or pd.PHRASE), answers, tail=tail)

    def step(cmd):
        inner.sent(cmd)
        return world.step(cmd)
    out = run_skill_episode(planner, mid, "说", world.reset(), 3, step, adapter=adapter, tick_every=1, max_total_steps=990)
    return dict(out, calls=kit.policy.calls), mid, world


marks = lambda r, *kinds: [(y["step"], y["kind"]) for y in r["marks"] if y["kind"] in (kinds or ("picked", "done", "ready", "handback", "reposition"))]
says = lambda out: [(e["step"], e["kind"], (e["info"] or {}).get("why")) for e in out["events"] if e["kind"] in ("ask", "refused", "handback", "done")]
late = lambda t0: (lambda t: t >= t0)


# ======================================================================
# 第一关
# ======================================================================
def items(tmp):
    """→ [(名称, 过不过, 看到了什么)]。tmp：可以随便写的空目录。"""
    tmp, out, checked = Path(tmp), [], []

    def run(sc, **kw):
        r, rec, w = play(sc, **kw)
        checked.append(ps.self_check(rec))
        return r, rec, w

    def add(name, checks):
        out.append((name, all(ok for ok, _ in checks), "；".join(("" if ok else "✗ ") + s for ok, s in checks)))
    ok5 = {5: late(120), 8: late(0)}                                # 第 120 步起碗在柜顶，炉子一直算开着

    # 拿起、停住、报拿稳
    r, rec, w = run(Script(preds=ok5))
    f, h = r["f"], rec["hold"]
    same_pose = np.abs(rec["state_eef_pos"][f + 5:f + 81] - rec["state_eef_pos"][f]).max()
    add("拿起、停住、报拿稳", [(f == F0 and marks(r)[0] == (f + 10, "picked") and r["marks"][0]["info"]["stopped_at"] == f, f"第 {f} 步触发就停住，第 {marks(r)[0][0]} 步报拿稳了"),
                                (h[f:f + 80].tolist() == [1] * 80 and (rec["action_cmd"][f:f + 80, -1] == 1).all() and same_pose < 1e-9, "停着等 80 步，合着爪，手没动"),
                                (not any(f <= c < f + 80 for c in r["calls"]) and not rec["sampled"][f:f + 80].any(), "停住时没有调用策略"),
                                (r["commands"][1]["step"] == f + 80 and rec["stage"][f + 80] == 1, f"第 {f + 80} 步说去向，下一步就开始放")])
    c = []
    for name, sc, want in (("碗高恰好 30 毫米不算", Script(up=lambda t: 0.0 if t == 0 else 0.03 if t < 40 else 0.031, z0=0.0), 40), ("合爪以后才算", Script(grip=lambda t: 0.0 if t < 30 else 1.0), 30), ("第 300 步触发算", Script(up=lambda t: 0.05 * (t >= 300)), 300), ("第 301 步不算", Script(up=lambda t: 0.05 * (t >= 301)), None)):
        c.append(((x := run(sc, wait=20)[0])["f"] == want, f"{name}：f = {x['f']}"))
    x = run(Script(preds={1: late(0), 5: late(120)}), wait=20)[0]
    c.append((x["f"] == F0 and marks(x)[0][1] == "picked", "拿起时炉子的谓词一直是真的，也不会当成做完：不问去向的谓词"))
    add("触发", c)

    # 三个窗口
    low = lambda *bad: Script(up=lambda t: 0.0 if t < F0 else 0.0149 if t - F0 in bad else 0.05, preds=ok5)
    slim = lambda *bad: Script(wide=lambda t: 0.0019 if t - F0 in bad else 0.0021, preds=ok5)
    at = lambda r: (r["steps"] - F0, r["finish"])
    c = []
    for label, mk in (("碗高 14.9 毫米", low), ("开度 1.9 毫米", slim)):
        c.append(([at(run(mk(n))[0]) for n in (1, 10)] == [(10, "handback:unsure:first")] * 2, f"第 1 或第 10 步{label}：第 10 步停下交还"))
    c.append((at(run(low(0))[0])[1] == "plan_complete" and at(run(low(11))[0])[1] == "plan_complete", "第 0 步、第 11 步各有一步不满足：不拦"))
    r, rec, w = run(low(5))
    c.append((r["start_checks"] == [] and rec["action_cmd"][-1, -1] == 1 and rec["hold"][-1] == 1 and len(r["commands"]) == 2 and r["commands"][-1]["kind"] == "finish", "停在原地，合着爪，没移位，没下达别的，当步结束"))
    add("头一窗没过", c)
    add("末一窗没过", [([at(run(low(n))[0]) for n in (71, 80)] == [(80, "handback:unsure:last")] * 2, "第 71 或第 80 步不满足：第 80 步停下"), (at(run(low(70))[0])[1] == "plan_complete", "第 70 步不满足：不拦"),
                        (at(run(low(15), wait=20)[0]) == (20, "handback:unsure:last"), "等 1 秒的也查第 11～20 步")])
    add("中间连续 10 步不满足", [(at(run(low(*range(30, 40)))[0]) == (39, "handback:unsure:middle"), "第 30～39 步：第 39 步停下"), (at(run(low(*range(30, 39)))[0])[1] == "plan_complete", "只有 9 步：不拦"),
                                  (at(run(low(*range(30, 39), *range(40, 49)))[0])[1] == "plan_complete", "两段 9 步中间隔 1 步：不拼起来"), (at(run(low(*range(71, 81)))[0]) == (80, "handback:unsure:middle"), "和末一窗同一步满足：算中途先拦下")])
    c = []
    for label, (wide, up) in (("#9 的 198 号", CASE_198), ("#1 的 37 号", CASE_37)):
        s = lambda v: (lambda t: v[min(max(t - F0, 0), 20)] / 1000)
        x = run(Script(up=lambda t, u=s(up): 0 if t < F0 else u(t), wide=s(wide), preds=ok5))[0]
        c.append((at(x) == (10, "handback:unsure:first") and min(wide[1:11]) >= 2, f"{label}：前 10 步开度都够（最小 {min(wide[1:11])} 毫米），碗高到第 10 步只剩 {up[10]} 毫米，拦下"))
    add("开度够、碗已经落下的两个反例", c)
    r, rec, w = run(Script(grip=lambda t: -1.0))
    add("没拿起来就超时", [(at(r) == (300 - F0, "handback:not_picked") and rec["hold"].max() == 0 and r["start_checks"] == [], "走满 300 步，报没拿起来，结束")])

    # 移位、停满、超时
    r, rec, w = run(Script(preds=ok5))
    m = dict((k, s) for s, k in marks(r))
    b = m["ready"]
    n = int((rec["phase"] >= 0).sum())
    d1, d2 = (s for s, k in marks(r) if k == "done")
    add("手里有碗不移位，没有就移位", [(d1 == 129 and not (rec["phase"][:b] >= 0).any(), "说去向时离起始区域 60 厘米，也没查、没移"), ([x["step"] for x in r["start_checks"]] == [b] and n > 3 and (rec["phase"][b:b + n] >= 0).all() and (rec["action_cmd"][b:b + n, -1] == -1).all(), f"说开炉子时手里没碗：照旧移位 {n} 步，张着爪")])
    add("做完张爪停住", [(b == d1 + 60 and (rec["hold"][d1:b] == -1).all() and (rec["action_cmd"][d1:b, -1] == -1).all() and np.abs(rec["state_eef_pos"][d1 + 5:b + 1] - rec["state_eef_pos"][d1]).max() < 1e-9, f"第 {d1} 步放好，张着爪停满 60 步才说开炉子"),
                            (r["steps"] == d2 + 20 and (rec["hold"][d2:] == -1).all() and r["finish"] == "plan_complete", "开好以后停 20 步，结束"), (not any(d1 <= c < b + n for c in r["calls"]), "停住和移位时没有调用策略")])
    r, rec, w = run(Script(preds=ok5), wait=20)
    c = [(r["steps"] == 129 + 60 and r["finish"] == "plan_complete" and marks(r)[-1] == (189, "ready"), "不接着做的，停 60 步结束")]
    # 没停满就说下一件：先记着，停满那一步自己开始
    world = World(Script(preds=ok5))
    kit = kit_of(world)
    mid = pw.Recorded(kit.policy, kit.cfg, kit.encode, lambda t: world.check(kit.goals[t]), start_regions=None, done_hold=10, pick=pd.PICK, carrier="?", i_obj=0, places=TEXT.values(), max_pos=0.05, max_rot=0.5)
    mid.reset(world.reset(), 5)
    mid.set_instruction(pd.PICK)
    from cerebel.control import ControlAdapter
    ad, seen = ControlAdapter(kit.action_spec, world.control_spec), []
    while mid.step < 200:
        cmd = ad(mid.act(), mid.state)
        mid.sent(cmd)
        ev = mid.observe(world.step(cmd))
        seen += [(mid.step, ev.kind)] if ev is not None else []
        if mid.step in (F0 + 80, 135):
            mid.set_instruction(TEXT[5] if mid.step == F0 + 80 else pd.STOVE)
    c.append(((129, "done") in seen and (189, "ready") in seen and (199, "done") in seen and mid.marks[2]["info"]["then"] == pd.STOVE, "停到第 6 步就说下一件：先记着，停满 60 步那一刻自己开始"))
    add("放好以后停满再接下一件", c)
    r, rec, w = run(Script(preds={8: late(0)}))
    r2, rec2, _ = run(Script(preds={5: late(120)}))
    b2 = next(s for s, k in marks(r2) if k == "ready") + int((rec2["phase"] >= 0).sum())
    add("放超时、开炉子超时", [(at(r) == (80 + 240, "handback:timeout") and (rec["phase"] < 0).all(), "放满 240 步：当步停住，结束"), (r2["steps"] == b2 + 300 and r2["finish"] == "handback:timeout", "开炉子满 300 步（移位不算在里面）：同样")])
    r, rec, w = run(Script(up=lambda t: 0.05 * (t >= 300), preds={5: late(720), 8: lambda t: False}), wait=200, then=[pd.STOVE])
    add("整回合上限", [(r["steps"] == 990 and r["finish"] == "max_total_steps", "拖到 990 步就停，写明原因")])
    ends = {k: run(Script(preds={5: late(100 + d)}), wait=80)[0] for k, d in (("最后一步", 231), ("晚一步", 232))}
    add("第 240 步", [(marks(ends["最后一步"], "done")[0][0] == 340 and ends["晚一步"]["finish"] == "handback:timeout" and ends["晚一步"]["steps"] == 340, "恰好第 240 步满 10 步算放好，晚一步算超时")])

    # 随机流
    S = lambda **kw: play(Script(preds=ok5), **kw)[0]
    import torch
    start_noise = lambda s: pw.digest(torch.Generator().manual_seed(s).get_state().numpy())
    r = S(seed=7)
    first = {i: next(x["noise"] for x in r["samples"] if x["instr"] == i) for i in (0, 2, 4)}
    a = {W: [x["noise"] for x in S(seed=7, wait=W, then=[], tail=60)["samples"] if x["instr"] == 2] for W in (20, 80)}
    add("随机流按动作阶段重设", [(first == {0: start_noise(7), 2: start_noise(1_000_007), 4: start_noise(2_000_007)}, "拿起用回合种子，放加 1,000,000，开炉子加 2,000,000"), (a[20][:len(a[80])] == a[80] and len(a[80]) > 1, "等多久都用同样的后段噪声")])

    # 停住的命令
    mid = pw.HoldMiddle(None, Config(), None, None, pick=pd.PICK, carrier="?", i_obj=0, places=(), max_pos=0.05, max_rot=0.5)
    world, most = World(Script()), [0.0, 0.0]
    mid.state = world.reset()
    mid.hold = goal = np.array([0.3, -0.1, 1.2]), Rotation.from_rotvec([0.2, -0.9, 0.7]).as_quat(), -1.0
    for _ in range(12):
        x = mid.act()
        most = [max(most[0], np.linalg.norm(x.dpos)), max(most[1], np.linalg.norm(x.drot))]
        mid.state = world.step(np.r_[x.dpos / 0.05, x.drot / 0.5, x.gripper])
    gap = np.linalg.norm(world.p - goal[0]), (world.R * Rotation.from_quat(goal[1]).inv()).magnitude()
    add("停住的命令", [(max(gap) < 1e-9 and abs(most[0] - 0.05) < 1e-12 and abs(most[1] - 0.5) < 1e-12 and x.gripper == -1, "从 30 厘米、66 度外回到停下的位姿，每步不超过 5 厘米、0.5 弧度")])

    # 卡片：另起进程教，这里读
    root = tmp / "sys"
    code = "import sys, pathlib; from cerebel.evaluation.pickwait_synth import teach; from cerebel.runtime.cards import CardStore; m = teach(pathlib.Path(sys.argv[1])); print(CardStore(m[1]).say('rule-2'))"
    said = subprocess.run([sys.executable, "-c", code, str(root)], capture_output=True, text=True, check=True).stdout.strip()
    mem = (root / "upper.json", root / "cards")
    c = [(CardStore(mem[1]).say(pd.SKILL) == said and json.loads(mem[0].read_text())["phrases"] == {pd.PHRASE: {"skill": pd.SKILL}}, "另一个进程教完存盘退出，这里读回来念的一样；上层文件里只有一条对应")]
    for i, (k, name) in enumerate(NAMES.items()):
        sc = Script(preds={k: late(120), 8: late(0)})
        (r, a, _), (e, b, _) = run(sc, memory=mem, target=k, seed=i), run(sc, target=k, seed=i)
        n, d = ps.whole_diff(a, b)
        c.append((not d and r["finish"] == "plan_complete" and [x[1] for x in r["issued"]] == [pd.PICK, TEXT[k], pd.STOVE], f"只说“备餐”，答“{name}”：{n} 步，与明说逐位相同"))
    n_diff = 0
    for i in range(40):                                             # 剧本随机：成的、拦下的、超时的都有
        sc, k = chance(i), SOURCES[i % 3]
        n_diff += bool(ps.whole_diff(run(sc, memory=mem, target=k, seed=i)[1], run(sc, target=k, seed=i)[1])[1])
    c.append((n_diff == 0, f"40 个随机剧本，照卡片和明说不同的 {n_diff} 个"))
    add("存盘、重启、读回，照着做", c)
    o, mid, w = talk(mem, [(40, "冰箱"), (80, "柜顶")])
    c = [(says(o)[:2] == [(F0 + 10, "ask", None), (F0 + 40, "ask", "not_in_list")] and o["finish"] == "plan_complete", "答“冰箱”：再问一次，之后答“柜顶”照样做完"), (not any(F0 <= x < F0 + 80 for x in o["calls"]) and [x[1] for x in mid.issued] == [pd.PICK, TEXT[5], pd.STOVE], "中间没有动，也没有下达别的"),
         (o["events"][0]["info"]["question"] == pd.QUESTION and o["events"][0]["info"]["options"] == ["炉子", "柜顶", "盘子"] and o["events"][-1]["info"]["place"] == "柜顶", "问的话、能选的地方、最后放在哪都带着")]
    o, *_ = talk(mem, [(40, "冰箱")])
    c.append((o["finish"] == "ask:not_in_list" and o["steps"] == F0 + 40, "没有别的话可答：停在那里结束"))
    add("答了不认识的地方：不动，再问", c)
    CardStore(mem[1]).save(from_form("rule-1", [(TEXT[1], "放"), (pd.STOVE, "开")], order=ANY))
    c = []
    for word in ("rule-1", pd.SKILL, pd.STOVE, TEXT[9], pd.PICK):
        o, mid, w = talk(mem, [(40, word), (80, "柜顶")])
        e = next(e for e in o["events"] if e["kind"] == "refused")
        c.append(((e["step"], e["info"]["why"]) == (F0 + 40, "hand_full") and "手里有碗" in e["info"]["text"] and not any(F0 <= x < F0 + 80 for x in o["calls"]) and o["finish"] == "plan_complete", f"“{word}”"))
    add("等到一半换成别的口令：不动，说明手里有碗", c)
    o, mid, w = talk(mem, [(80, "柜顶")], sc=low(*range(71, 81)))
    c = [(o["finish"] == "handback:unsure:middle" and says(o)[-1] == (F0 + 80, "handback", "unsure"), "等的时候没把握：整件交还")]
    o, mid, w = talk(mem, [(80, "柜顶")], sc=low(75))
    c.append((o["finish"] == "handback:unsure:last" and [x[1] for x in mid.issued] == [pd.PICK, TEXT[5]] and mid.inner.n == 0, "答的那一刻末一窗没过：没有开始放，交还"))
    add("照卡片时没把握拿稳", c)
    old = CardStore(mem[1])
    def refuse(f, kind):
        try:
            f()
        except CardError as e:
            return e.kind == kind
        return False
    broken = lambda change: (lambda card: (change(card), old.save(card)))(json.loads(old.path(pd.SKILL).read_text()))
    c = [(refuse(lambda: old.resolve(pd.SKILL, FAR), "bad_card") and refuse(lambda: old.resolve_slots("rule-1", FAR), "bad_card"), "两种卡片不能换着用"), (refuse(lambda: old.resolve_slots(pd.SKILL, [TEXT[1]]), "missing_skill"), "缺了要用的指令")]
    c.append((all(refuse(lambda g=g: broken(g), "bad_card") for g in (lambda x: x.pop("carrier"), lambda x: x["steps"].pop(2), lambda x: x["steps"][1]["options"].clear(), lambda x: x["steps"][1]["options"].update(炉子="x", 桌子="x"), lambda x: x["steps"][2].update(put="stove"), lambda x: x["steps"].reverse(),
                                                                                lambda x: x["on_unsure"].update(value="go"), lambda x: x["steps"][0].update(source="猜的"), lambda x: x["steps"].append(dict(x["steps"][3])), lambda x: x.update(version=0))), "改坏一处的卡片存不进去（10 种）"))
    world = World(Script())
    kit = kit_of(world)
    mid = SkillMiddle(pw.HoldMiddle(kit.policy, kit.cfg, kit.encode, lambda t: False, pick=pd.PICK, carrier="?", i_obj=0, places=(), max_pos=0.05, max_rot=0.5), lambda t: False, old, FAR)
    mid.reset(world.reset(), 0)
    mid.set_instruction(pd.SKILL)
    c.append((mid.take_report().info["why"] == "bad_card", "A 的执行器拿到带空位的卡片：报卡片不对，不动"))
    add("卡片写坏、用错", c)
    old.delete(pd.SKILL)
    o, mid, w = talk(mem, [(80, "柜顶")])
    c = [(o["finish"] == "refused:unknown_skill" and o["steps"] == 0 and not w.cmds, "删掉卡片：不认识，0 个动作")]
    o, mid, w = talk(mem, [(80, "柜顶")], first="没教过")
    c.append((o["finish"] == "unknown_phrase" and not w.cmds, "没教过的口令：上层就不认识"))
    add("删掉卡片又不认识", c)

    for i in range(80):
        run(chance(1000 + i), wait=(20, 80, 200)[i % 3], target=SOURCES[i % 2], seed=i, carrier=("stove", "new")[i % 2])
    wrong = [x for x in checked if x]
    add("每个回合从逐步的数组重算，都对得上", [(not wrong, f"{len(checked)} 个回合，不同 {len(wrong)} {wrong[:2] or ''}")])
    from cerebel.evaluation import memory_synth
    (tmp / "a").mkdir()
    res = memory_synth.items(tmp / "a")
    bad = [str(n) for n, _, ok, _ in res if not ok]
    add("A 第一关原来的 14 条", [(not bad and [n for n, *_ in res][:14] == list(range(1, 15)), f"{len(res)} 项（14 条和另加的一项），没过 {bad or 0}")])
    return out


def chance(i, key=20261230):
    """随机剧本：触发早晚、等待里会不会掉、谓词什么时候真。"""
    rng = np.random.default_rng([key, i])
    a, never = int(rng.integers(8, 60)) if rng.random() < 0.9 else int(rng.integers(285, 310)), rng.random() < 0.05
    drop = a + int(rng.integers(1, 260)) if rng.random() < 0.3 else 10 ** 6
    back = drop + int(rng.integers(1, 25))
    spans = {k: [(int(x), int(x + rng.integers(1, 60))) for x in a + rng.integers(1, 700, rng.integers(0, 9))] for k in (*SOURCES, 8)}
    return Script(up=lambda t: 0.05 * (t >= a) * (0.2 if drop <= t < back else 1), grip=lambda t: -1.0 if never or t < 5 else 1.0, preds={k: (lambda t, v=v: any(p <= t <= q for p, q in v)) for k, v in spans.items()})


# ======================================================================
# 假批次
# ======================================================================
def fake_record(t):
    """清单里的一项 → 一个假记录。同一载体、同一编号到停住逐位相同，等得久的与等得短的在共同等的那一段相同；说了去向以后按（去向、等多久）各走各的。接触、碗的滑动、放稳都是编的。"""
    i, c, k, W = t["episode"], int(t["carrier"] == "new"), t["target"], t["wait"]
    open_, own = np.random.default_rng([91, i, c]), np.random.default_rng([92, i, c, k, W])
    never, a = open_.random() < 0.05, int(open_.integers(12, 60))
    drop = a + int(open_.integers(2, 210)) if open_.random() < 0.15 else 10 ** 6
    said = a + W
    good, goal = own.random() < 0.9, said + int(own.integers(20, 200))
    lost = goal + 40 if own.random() < 0.05 else 10 ** 6
    stove = own.random() < 0.9
    other = (own.integers(0, 3), goal + int(own.integers(0, 12))) if own.random() < 0.05 else None
    preds = {j: (lambda x: False) for j in SOURCES} | {8: lambda x: stove and x > goal + 90}
    if other:
        preds[SOURCES[other[0]]] = lambda x: other[1] <= x
    preds[k] = lambda x: good and goal <= x < lost
    sc = Script(up=lambda x: 0.05 * (x >= a) * (0.1 if x >= drop else 1), grip=lambda x: -1.0 if never or x < 5 else 1.0, preds=preds)
    r, rec, _ = play(sc, t)
    T, f, m = r["steps"], r["f"], rec["contact_mask"]
    if f is not None:
        e = min(T, f + W)                                           # 等待：滑动、单指、碰桌面，都只看开头
        n = 201
        slip = np.cumsum(np.random.default_rng([93, i, c]).normal(0, 2e-4, (n, 3)), 0) * [1, 1, 0]
        rec["state_obj_pos"][f + 1:e + 1, 0] += slip[:e - f]
        one, tab = (np.random.default_rng([94, i, c, j]).random(n) < p for j, p in ((0, 0.02), (1, 0.004)))
        m[f:e, 1][one[:e - f]] = 1
        m[f:e, COL["table"]][tab[:e - f]] = 1
        rec["state_obj_pos"][e + 1:, 0] += slip[e - f - 1]
        d = ps.reported(r)
        if d:                                                       # 报完成前后放手，落在目标上；少数放得晚，或者停住以后还在动
            u = d + (int(own.integers(-5, 1)) if own.random() < 0.8 else int(own.integers(5, 50)))
            m[u - 1:] = 0
            m[u - 1:, next(j for j, (b, s) in enumerate(BODY.items()) if (s if SUPPORT[k][0] == "class" else b) == SUPPORT[k][1])] = 1
            if own.random() < 0.05:
                rec["state_obj_pos"][d + 50:, 0, 0] += 0.002
    for x in rec["meta"]["samples"]:
        x["hist"] = rs.history_digest(rec, x["step"])
    rec["fixture_pos"][:] = 0.01 * i
    return rec


def main():
    with tempfile.TemporaryDirectory() as d:
        res = items(d)
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
