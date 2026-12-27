"""把"放完先抬手"写进流程：合成检查（任务见 docs/gen2/retreat.md"写进流程"一节），不开仿真。

    python -m cerebel.evaluation.adopt_synth
假场景、剧本沿用 C 和 E 的合成检查。三个对照：改之前的代码（从 git 取 adopt_design.BEFORE 那一份）、E 的 RetreatMiddle、E 的离线重算。
"""
import contextlib
import subprocess
import sys
import tempfile
import types
from functools import cache, partial
from pathlib import Path

import numpy as np

from cerebel.control import ControlAdapter
from cerebel.evaluation import adopt_stats as st
from cerebel.evaluation import pickwait as pw
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation import retreat as rr
from cerebel.evaluation import retreat_design as rd
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation import retreat_synth as rs
from cerebel.evaluation.adopt_design import BEFORE
from cerebel.evaluation.pickwait_flow import FLOW
from cerebel.evaluation.redirect_design import NAMES, SOURCES, TEXT
from cerebel.runtime import Repositioner, StallDetector
from cerebel.runtime.cards import CardStore
from cerebel.runtime.pickwait import LiftOff

S, LOW = rs.S, rs.far(0.8)                                          # 默认剧本第 189 步停满；LOW：起始区域比手低，移位不抬，直接平移
X = FLOW["lift_off"]
PLATE, TOP = TEXT[9], TEXT[5]
OK5 = rs.OK5


@cache
def before(commit=BEFORE):
    """某个提交上的三个模块：中间层、接线、E 的中间层。后两个里的导入改指旧的那份。→ (接线, E)。"""
    root = Path(__file__).resolve().parents[3]
    def load(path, name, swap):
        text = subprocess.run(["git", "-C", str(root), "show", f"{commit}:{path}"], capture_output=True, text=True, check=True).stdout
        for a, b in swap:
            if text.count(a) != 1:
                raise RuntimeError(f"{path} 里“{a}”出现 {text.count(a)} 次")
            text = text.replace(a, b)
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        exec(compile(text, f"{commit}:{path}", "exec"), mod.__dict__)
        return mod
    middle, wires = f"_{commit}_middle", f"_{commit}_wiring"
    load("src/cerebel/runtime/pickwait.py", middle, ())
    swap = [("from cerebel.runtime.pickwait import HoldMiddle", f"from {middle} import HoldMiddle")]
    old = subprocess.run(["git", "-C", str(root), "show", f"{commit}:src/cerebel/evaluation/pickwait.py"], capture_output=True, text=True, check=True).stdout
    if "asdict(lift_off)" in old:                                   # 旧接线把抬手的配置整个抄进结果：后来加的开关（always）那时没有，不抄
        swap.append(("dict(asdict(lift_off), after=", 'dict({k: v for k, v in asdict(lift_off).items() if k != "always"}, after='))
    wiring = load("src/cerebel/evaluation/pickwait.py", wires, swap)
    return wiring, load("src/cerebel/evaluation/retreat.py", f"_{commit}_retreat", [("from cerebel.evaluation import pickwait as pw", f"import {wires} as pw"), ("from cerebel.runtime.pickwait import OPEN", f"from {middle} import OPEN")])


class SynLog(base.SynLog):
    def before_step(self, now, action, cmd):
        super().before_step(now, action, cmd)
        if "lift" in now:
            self._put(lift=np.int8(now["lift"]))


def play(run, sc, task, memory=None, region=LOW, lid=None):
    """→ (结果, 记录)。run：pickwait.run_pickwait（新的、改之前的、打开抬手的）。"""
    world = rs.World(sc, lid)
    kit = base.kit_of(world)
    kit.regions, log = {**kit.regions, pd.STOVE: region}, SynLog(world)
    r = run(world, kit, task, None, log, memory)
    return dict(r, calls=kit.policy.calls), log.record(dict(task, **r))


ON, OFF = partial(pw.run_pickwait, **FLOW), pw.run_pickwait
spoken = lambda k=5, seed=0, then=None: dict(rs.task_of("retreat", target=k, seed=seed), then=then or [pd.STOVE])
card_of = lambda k=5, seed=0: dict(spoken(k, seed), card=True)


def same(a, b):
    """两次运行完全一样：结果的每一项、策略被调用的步、记录的列和每一列的字节。"""
    (r, x), (q, y) = a, b
    return r == q and set(x) == set(y) and x["meta"] == y["meta"] and all(st.hs.same(x[k], y[k]) for k in x if k != "meta")


def same_but_lift(a, b):
    """打开、但没有抬：除了多出来的那一列（全是 0）和两项配置，和关着完全一样。"""
    (r, x), q = a, b
    y = dict({k: v for k, v in x.items() if k != "lift"}, meta={k: v for k, v in x["meta"].items() if k not in ("lifts", "lift_off")})
    return not x["lift"].any() and r["lifts"] == [] and same(({k: v for k, v in r.items() if k not in ("lifts", "lift_off")}, y), q)


def chance(i, key=20270101):
    """第 i 个随机情形：剧本、去向、起始区域高低、天花板（一半有，用来造"没退开"）。"""
    g = np.random.default_rng([key, i])
    lid = (int(g.integers(100, 400)), lambda t, v=float(g.uniform(0, 0.08)): v) if g.random() < 0.5 else None
    return base.chance(3000 + i), SOURCES[i % 3], rs.far(float(g.uniform(0.6, 1.3))), lid


class Drive:
    """直接对中间层说话：said = {第几步之后: 说什么}，0 = 一开始。跑到第 until 步。slot：外面再包照卡片的执行器。code：用哪一份代码（pw = 现在的，before(提交)[0] = 旧的）。"""

    def __init__(self, said, sc=None, region=LOW, lid=None, lift_off=X, until=260, carrier="?", regions=None, seed=7, slot=None, code=pw):
        world = rs.World(sc or base.Script(preds=OK5), lid)
        kit = base.kit_of(world)
        regions = {**kit.regions, pd.STOVE: region, **(regions or {})}
        self.inner = code.Recorded(kit.policy, kit.cfg, kit.encode, lambda t: world.check(kit.goals[t]), stall=StallDetector(), start_regions=regions, repositioner=Repositioner(), done_hold=10, pick=pd.PICK, carrier=carrier, i_obj=0, places=TEXT.values(), max_pos=0.05, max_rot=0.5, lift_off=lift_off)
        self.mid = self.inner if slot is None else code.SlotMiddle(self.inner, CardStore(slot[1]), kit.goals)
        self.world, self.kit = world, kit
        self.go(said, until, seed)

    def go(self, said, until, seed=7):
        """新的一轮：从 reset 开始。"""
        mid, world, kit = self.mid, self.world, self.kit
        ad, self.now, self.z, self.events, self.p = ControlAdapter(kit.action_spec, world.control_spec), [], [], [], []
        kit.policy.calls = []
        mid.reset(world.reset(), seed)
        self.z.append(world.p[2])
        self.p.append(world.p.copy())
        for t in range(until + 1):
            if t:
                cmd = ad(mid.act(), self.inner.state)
                self.inner.sent(cmd)
                ev = mid.observe(world.step(cmd))
                self.now.append(dict(self.inner.now))
                self.z.append(world.p[2])
                self.p.append(world.p.copy())
                self.events += [ev] if ev is not None else []
            if t in said:
                mid.set_instruction(said[t])
                r = mid.take_report()
                self.events += [r] if r is not None else []
        self.cmds, self.calls = np.array(world.cmds), kit.policy.calls

    col = lambda self, k: np.array([x.get(k, 0) for x in self.now])
    lifted = property(lambda self: (np.flatnonzero(self.col("lift")) + 1).tolist())
    first_move = property(lambda self: next((t + 1 for t in range(S, len(self.now)) if self.now[t]["phase"] >= 0), None))      # 停满以后第一次移位的步

    def kinds(self, *want):
        return [(e.step, e.kind) for e in self.events if e.kind in want]


BASIC = {0: pd.PICK, 100: TOP, S: pd.STOVE}                         # 拿起，第 100 步说柜顶（第 129 步放好），停满说打开炉子
span = lambda n=X.steps: list(range(S + 1, S + n + 1))


@contextlib.contextmanager
def broken():
    """故意写错的一个：抬完不重启移位器，接着用抬之前启动的那次。"""
    class Stale(pw.Recorded):
        def _lifted(self):
            self.repositioner.start, keep = lambda *a: True, self.repositioner.start
            ev = super()._lifted()
            self.repositioner.start = keep
            return ev
    keep, pw.Recorded = pw.Recorded, Stale
    try:
        yield
    finally:
        pw.Recorded = keep


# ======================================================================
def items(tmp):
    """→ [(名称, 过不过, 看到了什么)]。tmp：可以随便写的空目录。"""
    out, again = [], []
    mem = base.teach(Path(tmp) / "sys")

    def add(name, checks):
        out.append((name, all(ok for ok, _ in checks), "；".join(("" if ok else "✗ ") + s for ok, s in checks)))

    def on(sc, task, memory=None, **kw):
        """打开跑一次，顺便用 E 的离线重算核一遍。"""
        r, rec = play(ON, sc, task, memory, **kw)
        again.append(rt.self_check(st.as_e(rec), kw.get("region", LOW)))
        return r, rec

    # 关着 = 改之前
    wiring, old_e = before()
    c, n = [], 0
    for label, N, task, memory in (("明说", 60, spoken, None), ("照卡片", 30, card_of, mem)):
        diff = 0
        for i in range(N):
            sc, k, region, lid = chance(i)
            a, b = (play(run, sc, task(k, i), memory, region, lid) for run in (OFF, wiring.run_pickwait))
            diff, n = diff + (not same(a, b)), n + a[0]["steps"]
        c.append((not diff, f"{label} {N} 个随机剧本，不同 {diff}"))
    add("关着时和改之前的代码逐步相同", [*c, (n > 0, f"共 {n:,} 步，结果、每一列、策略被调用的步都比")])
    diff = 0
    for i in range(30):
        sc, k, region, lid = chance(100 + i)
        a, b = (rs.play(sc, rd.ORDER[i % 3], region, lid, middle=m, target=k, seed=i)[:2] for m in (rr.RetreatMiddle, old_e.RetreatMiddle))
        diff += not same(a, b)
    add("E 的中间层接在改过的父类上，和接在改之前的父类上相同", [(not diff and issubclass(old_e.RetreatMiddle, wiring.Recorded) and not issubclass(old_e.RetreatMiddle, pw.Recorded), f"三支共 30 个随机剧本，不同 {diff}")])

    # 打开 = E 的退开
    c, seen = [], {"抬了": 0, "没退开": 0, "没抬": 0}
    for label, N, task, memory, arm in (("明说", 60, spoken, None, "on"), ("照卡片", 40, card_of, mem, "on_card")):
        diff = []
        for i in range(N):
            sc, k, region, lid = chance(200 + i)
            r, rec = on(sc, task(k, i), memory, region=region, lid=lid)
            q, old, _ = rs.play(sc, "retreat", region, lid, target=k, seed=i)
            old["flat"][:, 4] = 0                                   # E 的假记录在这一列填了个占位的关节角
            diff += st.compare(rec, old, arm)[3] + ([] if r["calls"] == q["calls"] else ["策略被调用的步"])
            seen["没退开" if r["finish"] == rt.GAVE_UP else "抬了" if r["lifts"] else "没抬"] += 1
        c.append((not diff, f"{label} {N} 个随机剧本，不同 {len(diff)} {diff[:2] or ''}"))
    add("打开时和 E 的退开逐步相同", [*c, (min(seen.values()) >= 5, "其中" + "，".join(f"{k} {v}" for k, v in seen.items()))])

    c = []
    for label, task, memory in (("明说", spoken(), None), ("照卡片", card_of(), mem)):
        r, rec = on(base.Script(preds=OK5), task, memory)
        z = rec["state_eef_pos"][:, 2]
        flat = np.flatnonzero(rec["phase"] == 1)
        c.append((r["finish"] == "plan_complete" and (np.flatnonzero(rec["lift"]) + 1).tolist() == span() and abs(z[S + 20] - z[S] - 0.06) < 1e-9 and rec["phase"][S + 20] >= 0 and np.abs(z[flat + 1] - z[S] - 0.06).max() < 1e-9 and (rec["action_cmd"][S:S + 20, -1] == -1).all(),
                  f"{label}：停满后抬第 1～20 步，净升 6 厘米，爪张着；第 21 步起移位，全程高 6 厘米，走完"))
    for label, task, memory in (("明说", spoken(), None), ("照卡片", card_of(), mem)):
        for lid, want in ((0.0501, "plan_complete"), (0.0499, "handback:not_clear")):
            r, rec = on(base.Script(preds=OK5), task, memory, lid=(S, lambda t, v=lid: v))
            ok = r["finish"] == want
            if want != "plan_complete":
                e = r["events"][-1]
                ok &= r["steps"] == S + 20 and not (rec["phase"] >= 0).any() and rec["hold"][-1] == -1 and rec["action_cmd"][-1, -1] == -1 and not rec["sampled"][S:].any() and (e["kind"], e["info"]["why"]) == ("handback", "not_clear") and abs(e["info"]["rise"] - lid) < 1e-9 and "dropped" not in e["info"]
                ok &= memory is None or (e["info"]["finished"], e["info"]["place"]) == ([TOP], "柜顶")
            c.append((ok, f"{label}，净升 {100 * lid:.2f} 厘米：" + ("照常移位" if want == "plan_complete" else "第 20 步停住交还，爪张着，没有移位")))
    x = Drive(BASIC, lid=(S, lambda t: 0.03), until=300)
    c.append((x.kinds("handback") == [(S + 20, "handback")] and x.first_move is None and (x.col("hold")[S:] == -1).all() and np.abs(np.array(x.z[S + 22:]) - x.z[S + 20]).max() < 1e-9 and x.inner.lifting is None, "交还以后没人说话：停在原地，一直不动"))
    add("升够、没升够", c)

    inside = {"pos_mean": play(OFF, base.Script(preds=OK5), spoken())[1]["state_eef_pos"][S].tolist(), "rms_radius": 0.01, "quat_mean_xyzw": [0, 0, np.sin(0.3), np.cos(0.3)]}
    c = [(same_but_lift(on(base.Script(preds=OK5), t, m, region=inside), play(OFF, base.Script(preds=OK5), t, m, region=inside)), s) for s, t, m in (("明说", spoken(), None), ("照卡片", card_of(), mem))]
    add("不用移位的不抬，和关着一样", c)

    # 范围
    less = LiftOff(X.after - {TOP}, X.before, X.up, X.least, X.steps)
    c = [(same_but_lift(play(partial(pw.run_pickwait, lift_off=less), base.Script(preds=OK5), spoken()), play(OFF, base.Script(preds=OK5), spoken())), "范围里去掉柜顶：放柜顶以后照旧直接移位")]
    r, rec = on(base.Script(preds={9: base.late(120), 8: base.late(S + 40)}), spoken(9))
    c.append((bool(r["lifts"]), "同样的场景放盘子：在范围里，抬"))
    x = Drive({**BASIC, 360: pd.STOVE}, until=380)
    d, y = x.kinds("done"), x.inner.start_checks[-1]
    c.append((len(d) == 3 and d[1][0] < 360 and x.lifted == span() and len(x.inner.lifts) == 1 and y["step"] == 360 and y["outside"] and x.now[360]["phase"] >= 0, f"刚做完的是打开炉子（第 {d[1][0]} 步），第 360 步再说打开炉子，也要移位：不抬"))
    add("放完的那句不在范围里", c)

    c = [(same_but_lift(play(ON, base.Script(preds=OK5), spoken(then=[PLATE])), play(OFF, base.Script(preds=OK5), spoken(then=[PLATE]))), "放柜顶以后说放盘子：照旧直接移位，和关着一样")]
    x = Drive({0: pd.PICK, 100: TOP, S: PLATE})
    c.append((x.lifted == [] and x.first_move == S + 1, "直接对中间层说也一样"))
    add("接的那句不在范围里", c)

    # 什么时候都不该触发的
    wide = LiftOff({*TEXT.values(), pd.STOVE, pd.PICK}, {*TEXT.values(), pd.STOVE, pd.PICK}, X.up, X.least, X.steps)      # 范围放到最宽
    near = {TEXT[1]: rs.far(0.9)}
    x = Drive({0: pd.STOVE}, lift_off=wide, until=40)
    c = [(x.lifted == [] and x.inner.lifts == [], "第一件事")]
    x = Drive({0: pd.PICK, 100: TOP, S: pd.PICK}, lift_off=wide, carrier=TEXT[1], regions=near)
    c.append((x.lifted == [] and x.first_move == S + 1, "放好以后又说拿起碗（要移位）：照旧直接移位"))
    sc = base.Script(preds={5: base.late(120), 8: base.late(10 ** 6)})
    x = Drive({0: pd.PICK, 100: TOP, S: PLATE, S + 5: pd.STOVE}, sc=sc)
    c.append((x.lifted == [] and x.first_move is not None and x.inner.last_done is None, "放好以后先说了放盘子，5 步后改说打开炉子：刚做完的那句已经清掉"))
    x = Drive({0: pd.PICK, 100: TOP, S: PLATE, 520: pd.STOVE}, sc=sc, until=560)
    c.append((x.kinds("handback") and x.kinds("handback")[0][0] < 520 and x.lifted == [] and x.now[520]["phase"] >= 0, "中间那句超时交还以后再说打开炉子"))
    # 2026-12-26 改过：原来这里断言"不再抬，直接移位（由上层定）"。没退开时手指可能还在碗里，移位会把碗带下来，Jingqi 批准改成锁住这一轮。逐条的检查在 edge_synth
    x = Drive({**BASIC, S + 30: pd.STOVE}, lid=(S, lambda t: 0.03 if t <= S + 20 else 1.0))
    c.append((x.kinds("handback") == [(S + 20, "handback"), (S + 30, "handback")] and x.lifted == span() and x.first_move is None and (x.col("hold")[S:] == -1).all(), "没退开交还以后上层又说打开炉子：不抬也不移位，再交还一次"))
    x = Drive({0: pd.PICK})
    c.append((x.lifted == [] and x.inner.held, "拿起以后停着等"))
    add("刚做完的那句，下一句开始就清掉", c)

    a, b = Drive(BASIC), Drive({0: pd.PICK, 100: TOP, 135: pd.STOVE})
    add("没停满就来的那句，停满以后照样抬", [(b.lifted == span() and np.array_equal(a.cmds, b.cmds) and a.calls == b.calls, "第 135 步说打开炉子，和停满才说的逐步相同")])

    # 抬的途中来新的一句
    c = []
    x = Drive({**BASIC, S + 7: PLATE})
    chk, noise = x.inner.start_checks[-1], pw.digest(__import__("torch").Generator().manual_seed(3_000_007).get_state().numpy())
    want = np.linalg.norm(x.p[S + 20] - np.asarray(base.FAR[PLATE]["pos_mean"]))
    c.append((x.lifted == span() and (chk["instruction"], chk["step"]) == (PLATE, S + 20) and abs(chk["dist"] - want) < 1e-12 and x.first_move == S + 21 and x.inner.n == 3 and len(x.inner.lifts) == 1 and x.inner.lifts[0]["rise"] >= 0.05, "第 7 步改说放盘子：抬满 20 步，用那时的位姿查放盘子的起始区域，第 21 步起移位，没有再抬"))
    c.append((x.inner.samples[-1]["noise"] is not None and next(s["noise"] for s in x.inner.samples if s["step"] > S) == noise and next(s["instr"] for s in x.inner.samples if s["step"] > S) == pd.CODES.index(PLATE), "随机流是第 4 个动作阶段的，做的是放盘子"))
    x = Drive({**BASIC, S + 7: pd.STOVE})
    c.append((x.lifted == span() and [y["step"] for y in x.inner.start_checks] == [S, S + 20] and x.first_move == S + 21 and x.inner.n == 3, "又说一遍打开炉子：重新查一次，也不抬第二次"))
    x = Drive({**BASIC, S + 3: PLATE, S + 19: TOP})
    c.append((x.inner.start_checks[-1]["instruction"] == TOP and x.inner.n == 3, "来了两句：算最后那句"))
    here = {PLATE: {"pos_mean": (x.p[S] + [0, 0, 0.06]).tolist(), "rms_radius": 0.01, "quat_mean_xyzw": [0, 0, 0, 1.0]}}
    x = Drive({**BASIC, S + 7: PLATE}, regions=here)
    c.append((x.lifted == span() and x.first_move is None and x.calls[-1] >= S + 20 and x.now[S + 20]["sampled"], "抬完正好在新一句的起始区域里：不移位，第 21 步直接做"))
    x = Drive({**BASIC, S + 7: PLATE}, lid=(S, lambda t: 0.03), until=300)
    e = [e for e in x.events if e.kind == "handback"]
    c.append((len(e) == 1 and e[0].step == S + 20 and e[0].info["why"] == "not_clear" and e[0].info["dropped"] == PLATE and x.inner.n == 2 and x.inner.pending is None and x.first_move is None and (x.col("hold")[S:] == -1).all(), "没退开：照样交还，记着的那句不做，事件里写明是哪句"))
    x = Drive({**BASIC, S + 7: pd.PICK}, sc=base.Script(preds=OK5, up=lambda t: 0.05 if 20 <= t < 125 or t >= 240 else 0.0))
    c.append((x.lifted == span() and x.now[S + 20]["sampled"] and x.now[S + 20]["instr"] == 0 and x.inner.f == 240, "改说拿起碗：抬满以后去拿，第 240 步拿起"))
    x = Drive({**BASIC, S + 20: PLATE})
    c.append((x.lifted == span() and x.inner.start_checks[-1]["step"] == S + 20 and x.inner.n == 3 and len(x.inner.lifts) == 1, "恰好抬完那一步来的：当场换过去，也不再抬"))
    a, b = Drive({**BASIC, S + 7: PLATE}), Drive({**BASIC, S + 7: PLATE}, slot=mem)
    c.append((np.array_equal(a.cmds, b.cmds) and b.lifted == span(), "外面包着照卡片的执行器，一样"))
    add("抬的途中来新的一句", c)

    # 坏版本
    with broken():
        r, bad = play(ON, base.Script(preds=OK5), spoken())
    said = rt.self_check(st.as_e(bad), LOW)
    old = rs.play(base.Script(preds=OK5), "retreat", LOW, seed=0)[1]
    z = bad["state_eef_pos"][:, 2]
    fell = z[np.flatnonzero(bad["phase"] == 1) + 1].min() - z[S]
    add("坏版本（抬完不重启移位器）查得出", [(fell < 0.001 and any("移位的命令" in y for y in said), f"平移时手又降回去，只比停满时高 {100 * fell:.1f} 厘米；离线重算查出来了"), ("action_cmd" in st.compare(bad, old, "on")[3], "和 E 的记录逐位比也查出来了"), (not rt.self_check(st.as_e(play(ON, base.Script(preds=OK5), spoken())[1]), LOW), "换回来就没有问题")])

    # 随机流
    start = pw.digest(__import__("torch").Generator().manual_seed(2_000_007).get_state().numpy())
    c, noise = [], {}
    for label, run, memory, task in (("打开", ON, None, spoken(seed=7)), ("关着", OFF, None, spoken(seed=7)), ("打开、照卡片", ON, mem, card_of(seed=7))):
        r, rec = play(run, base.Script(preds=OK5), task, memory)
        noise[label] = [s["noise"] for s in r["samples"] if s["step"] > S]
    n = min(map(len, noise.values()))
    c.append((n > 0 and all(v[0] == start and v[:n] == noise["关着"][:n] for v in noise.values()), "说打开炉子那一步重设成回合种子加 2,000,000；开不开抬手、照不照卡片，后面的噪声都相同"))
    r, rec = on(base.Script(preds={5: base.late(120), 8: base.late(0)}), spoken())
    c.append((not any(S <= t < S + 20 for t in r["calls"]) and not rec["sampled"][S:S + 20].any() and not rec["count"][S:S + 20].any(), "抬的 20 步没有调用策略，炉子的谓词一直是真的也不算进完成"))
    add("随机流照旧", c)

    c = []
    for kw in (dict(least=0.0), dict(least=0.07), dict(steps=0), dict(after="put the bowl on the plate")):
        try:
            LiftOff(**dict(dict(after=X.after, before=X.before, up=0.06, least=0.05, steps=20), **kw))
            c.append((False, f"{kw} 没有拒绝"))
        except ValueError:
            pass
    c.append(((X.up, X.least, X.steps, set(X.after), set(X.before)) == (rd.RISE, rd.NEED, rd.INSERT, set(TEXT.values()), {pd.STOVE}) and set(NAMES) == set(TEXT), "现在采用的数就是 E 测过的：6 厘米、5 厘米、20 步；三个放碗的去向之后、打开炉子之前"))
    add("配置", [*c, (True, "4 种写错的配置都拒绝")])
    wrong = [y for y in again if y]
    add("打开的每个回合用 E 的离线重算核一遍", [(not wrong, f"{len(again)} 个回合，不同 {len(wrong)} {wrong[:1] or ''}")])
    return out


def main():
    with tempfile.TemporaryDirectory() as d:
        res = items(d)
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
