"""看偏（K）的合成检查和假记录（设计见 docs/gen2/blur.md 第 6 节和登记），不开仿真。

    python -m cerebel.evaluation.blur_synth
真的 Blur、Align、Pausable、Cerebel、运行循环、摆场景的外壳和记录的写法；世界、策略借 J 的 align_synth，都是假的。J 的假对照也由它造。
例子  EXAMPLES 里的编号，登记要跑的每一格都齐，连同 J 的对照；50 个起点的编号，碗靠着盘子的两个起点也在里面；仿真状态 79 个数照真的列序，四元数是单位的
弄错  RUN_FAULTS 是跑的时候就错了：每一格一起错，记录和行为一致；DATA_FAULTS 是记录被改了。每种写明该由哪一条抓住，跑到报错的不算
"""
import json
import os
from collections import Counter
from functools import cache
from multiprocessing import Pool
from unittest import mock

import numpy as np

from cerebel.config import Config
from cerebel.evaluation import align as al
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import align_replay as ar
from cerebel.evaluation import align_stats as st
from cerebel.evaluation import align_synth as asyn
from cerebel.evaluation import blur as bl
from cerebel.evaluation import blur_design as bd
from cerebel.evaluation import blur_stats as bt
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, NOW, THING

TEXTS, GOALS, VEC = asyn.ps.TEXTS, asyn.ps.GOALS, asyn.VEC
EXAMPLES = ((1, 3), (2, 3), (7, 3), (9, 3), (9, 6), (9, 21), (7, 64), (2, 34))      # 3、64 号有偏 0 的；6、21 是碗靠着盘子的起点
FEW = ((1, 3), (7, 3), (9, 3))                                      # 每一格都有，跑的时候弄错的只试这几个


class World(asyn.World):
    """J 的假世界，只是没有怎么挪都不成的编号：K 要的编号在 J 里都挪得成。"""

    def shove(self, name, d):
        super().shove(name, d)
        self.wall.clear()


def play_j(t):
    """J 的一局：对准，或者现在。"""
    return asyn.play(t, world=World(t["instr"]))


def play(t, cls=None):
    """K 的一局，走真的 blur.run。"""
    k = t["instr"]
    scene = al.place(World(k), t, GOALS[k])
    log = asyn.Log(scene)
    r, full = bl.run(scene, asyn.kit_of(asyn.Route(k, Config().n_action_steps)), t, TEXTS[k], GOALS, t["start"], log=log, cls=cls or bl.Blur)
    rec = {**log.arrays({**t, **{a: b for a, b in r.items() if a not in t}, "placed": scene.told, "git_dirty": False}), **full}
    return dict(rec, meta=json.loads(str(rec["meta"])))


def feeds(saw):
    bad = ar.feeds_check(saw, VEC[TEXTS[saw["meta"]["instr"]]], None, Config())
    return bad, 0 if bad and bad[0].startswith("喂的次数") else len(saw["meta"]["feeds"])


@cache
def plan():
    return bt.by_id(bt.registered())


@cache
def tables():
    return bt.table(), asyn.table()


FROM = {"git_commit": "J 的提交", "git_dirty": False}


@cache
def controls(k, e):
    """J 的对照 {文件名: 记录}。"""
    out = {}
    for x in plan()[k, e]:
        for w in (ALIGN, NOW):
            if x[w] not in out:
                rec = play_j(ad.task(x["layout"], w, k, e))
                rec["meta"].update(FROM, batch=x[w].split("/")[0])
                out[x[w]] = rec
    return out


def runs(k, e, make=bd.task):
    """K 该跑的 {文件名: 记录}。"""
    return {x["file"]: play(make(x["layout"], x["blur"], x["mm"], k, e)) for x in plan()[k, e]}


@cache
def good(k, e):
    return runs(k, e)


def audit(k, e, K, J):
    """→ (抓住的是哪几条, 核没核全, 头几个问题)。"""
    got = bt.group(plan()[k, e], K, J, FROM["git_commit"], *tables(), feeds)
    want = bt.owed(plan()[k, e])
    n = Counter({x: got["n"][x] for x in want})
    want.pop("逐局"), n.pop("逐局")
    return {r for r, *_ in got["bad"]}, +n == +want, got["bad"][:3]


# ======================================================================
# 检查
# ======================================================================
def clean(ident):
    """每一格都跑一遍，照正式的核法核：没有问题，每一条都核全了；偏了的真的走得不一样。"""
    k, e = ident
    rules, full, some = audit(k, e, good(k, e), controls(k, e))
    bad = [f"#{k} {e} 号：{some}"] if rules or not full else []
    moved = {x["cell"]: good(k, e)[x["file"]]["state_eef_pos"].tobytes() != controls(k, e)[x[ALIGN]]["state_eef_pos"].tobytes() for x in plan()[k, e]}
    return bad + [f"#{k} {e} 号：{c} 该不该和 J 一样" for c, v in moved.items() if v != (not c.endswith("all0"))]


def zeros(ident):
    """偏 0：每个场景、几个编号，和 J 的对准整条逐位相同。"""
    k, bad = ident, []
    for a in (HERE, THING, GOAL):
        for e in (0, 3, 6, 21, 34, 121) if k in bd.who(a) else ():
            t = bd.task(a, bd.ALL, 0, k, e)
            old = play_j(ad.task(a, ALIGN, k, e))
            old["meta"].update(FROM)
            d = bt.zero_same(play(t), old)
            bad += [f"#{k} {a} {e} 号：{d[:3]}"] if d else []
    return bad


def line_rows(n, ks, lose):
    """手写的一批：每条指令前 lose[k] 个编号丢掉（看偏没做成、现在做成），别的都做成。"""
    return [{"instr": k, "episode": e, "start": e % ad.STARTS, "arms": {"a": {"success": e >= lose[k]}, "b": {"success": True}}} for k in ks for e in range(n)]


def on_the_line(job):
    """下界正好等于线的例子：丢几个、分给哪几条指令随便抽，挑出精确的下界正好压在线上的；精确分数都要判没过，同一批数用浮点数算，记下判反几批。→ (压在线上几批, 精确分数判反几批, 浮点数判反几批)"""
    line, n, ks = job
    pick, r, hit, wrong, flip = bt.picks(), np.random.default_rng([7, n, len(ks)]), 0, 0, 0
    for _ in range(160 if line else 3):
        low_, high = 0, -line * n * len(ks) // 100                  # 丢得越多下界越低：对半找
        share = r.dirichlet(np.ones(len(ks)) * 3)
        while low_ <= high:
            total = (low_ + high) // 2
            lose = dict(zip(ks, np.minimum(np.floor(share * total).astype(int), n).tolist()))
            rows = line_rows(n, ks, lose)
            low = bt.low_exact(rows, "a", "b", pick, ks, n)
            if low == line:
                hit, wrong, flip = hit + 1, wrong + (low > line), flip + (100 * st.contrast(rows, "a", "b", pick, ks, n)["ci"][0] > line)
                break
            low_, high = (total + 1, high) if low > line else (low_, total - 1)
    return hit, wrong, flip


ON_LINE = ((-10, 400, (7,)), (-10, 200, (7,)), (-5, 400, (1, 2, 7, 9)), (-5, 200, (1, 2, 7, 9)), (0, 100, (7, 9)), (0, 50, (1, 2, 7)))


def counting():
    """数法的手算例子：手偏的比例、没合过爪的、最高实测档、下界和 np.quantile 一样、标记点归哪件设施、清单和原文、两边的向量。"""
    bad, ok = [], lambda cond, what: None if cond else bad.append(what)
    x = bt.one("here", "all", 10, 9, 3)
    B = bt.aim(x, tables()[0])
    b, side = B[0], np.array([-B[0][1], B[0][0]])
    rec = lambda d: {"state_eef_pos": np.r_[np.zeros((4, 3)), [[*d, 0.5]], np.ones((3, 3))]}
    f = {"close": 5}
    r = lambda d, g=f: bt.hand(rec(d), rec((0.0, 0.0)), f, g, B, x)
    ok(abs(r(0.9 * b) - 0.9) < 1e-12 and abs(r(b + 3 * side) - 1) < 1e-12 and abs(r(-0.2 * b) + 0.2) < 1e-12, "手偏的比例")
    ok(r(b, {"close": None}) == st.NO_CLOSE, "没合过爪的不记成 0")
    J = lambda *v: {mm: [{"ok": True}, {"ok": y}] for mm, y in zip(bt.LEVELS, v)}
    ok([bt.highest(J(*v)) for v in ((1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1))] == [20, 15, 10, None], "连续通过的最高实测档")
    rng, pick = np.random.default_rng(0), bt.picks()
    rows = [{"instr": k, "episode": e, "start": e % ad.STARTS, "arms": {"a": {"success": bool(rng.random() < 0.7)}, "b": {"success": bool(rng.random() < 0.8)}}} for k in (1, 7) for e in range(400)]
    ok(all(abs(float(bt.low_exact(rows, "a", "b", pick, ks, 400)) - 100 * st.contrast(rows, "a", "b", pick, ks, 400)["ci"][0]) < 1e-10 for ks in ((1,), (7,), (1, 7))), "精确的下界和报出来的区间对不上")
    for sites in (["wooden_cabinet_1_x"] * 3 + ["flat_stove_1_x"] * 3 + ["wine_rack_1_x"], ["别的"] * 7):
        try:
            bd.owners(sites)
            ok(False, "认不出的标记点没有报错")
        except ValueError:
            pass
    every = {t["file"]: t for n in bd.BATCHES for t in bd.tasks(n)}
    L = bt.registered()
    ok(len(every) == len(L) == 5836 and all(all(every[y["file"]][z] == y[z] for z in ("layout", "blur", "mm", "instr", "episode", "start", "seed")) for y in L), "跑批的清单和设计原文里读出来的不同")
    ok(all(np.array(bd.vectors(y["instr"], y["episode"], y["blur"], y["mm"])).tobytes() == bt.aim(y, tables()[0]).tobytes() for y in L[::11]), "两边的向量不同")
    v = [bt.aim(bt.one("here", "all", mm, 7, 5), tables()[0]) for mm in bt.LEVELS]
    ok(all(np.abs(np.hypot(*w.T) * 1000 - mm).max() < 1e-12 for w, mm in zip(v, bt.LEVELS)) and np.abs(v[0] / 10 - v[2] / 20).max() < 1e-15 and len({tuple(np.round(w, 9)) for w in v[0]}) == 7, "大小、几档同方向、七样各有各的方向")
    one = {w: bt.aim(bt.one("here", w, 20, 1, 5), tables()[0]).any(1).tolist() for w in ("thing", "goal")}
    ok(one == {"thing": [True] + [False] * 6, "goal": [False] * 5 + [True, False]}, "只偏一端")
    return bad


# ======================================================================
# 跑的时候就弄错：每一格一起错
# ======================================================================
blur = lambda name, f: lambda: mock.patch.object(bl.Blur, name, f(getattr(bl.Blur, name)))
vector = lambda f: lambda: mock.patch.object(bd, "vectors", f(bd.vectors))


def _true_measure(log):
    """对准量的是真的位置；log：记下来的也照实，还是照"应该看到的"补。"""
    def make(real):
        def f(self, w, state):
            off = al.Align.measure(self, w, state)
            real(self, w, state)
            if not log:
                self.looks[-1]["seen"] = list(self.looks[-1]["real"])
            return off
        return f
    return make


def _nowhere(real):
    """两边都没有弄偏，记的却说偏了。"""
    return mock.patch.multiple(real, measure=_true_measure(True)(real.measure), dress=lambda self, f: al.Align.dress(self, f))


def _apart(real):
    """策略和对准看到的不是同一份：拼给模型的那份方向反了，记的、量的都对。"""
    def f(self, frame):
        keep, self.bias = self.bias, -self.bias
        try:
            return real(self, frame)
        finally:
            self.bias = keep
    return f


def _redraw(real):
    def f(self, frame):
        t = self.__dict__.setdefault("rng", np.random.default_rng(5)).random(7) * 2 * np.pi
        keep, self.bias = self.bias, np.hypot(*self.bias.T)[:, None] * np.stack([np.cos(t), np.sin(t)], 1)
        try:
            return real(self, frame)
        finally:
            self.bias = keep
    return f


def _also(key, at, how):
    """看到的那份里，别的数也动了。"""
    def make(real):
        def f(self, frame):
            g = real(self, frame)
            g[key] = g[key].copy()
            g[key][at] += how(self)
            return g
        return f
    return make


def _in_place(real):
    """没有拷贝，把真状态也改了。"""
    def f(self, frame):
        g = real(self, frame)
        frame["obj_pos"][...] = g["obj_pos"]
        return g
    return f


def _other(real):
    """真的用的和记下的不同：量的时候另偏了一点，记的还是应该看到的。"""
    def f(self, w, state):
        return real(self, w, state) + 1e-6
    return f


def _level(real):
    """10 毫米那一档，跑的、记的都成了 15。"""
    return lambda layout, blur, mm, k, e: dict(real(layout, blur, mm, k, e), mm=15 if mm == 10 else mm)


def _whose(real):
    """只偏一端的两格，哪一端弄反了，记的也反了。"""
    swap_ = {THING: GOAL, GOAL: THING}
    return lambda layout, blur, mm, k, e: dict(real(layout, blur, mm, k, e), blur=swap_.get(blur, blur))


def _other_end(real):
    return lambda k, b: real(k, THING) | real(k, GOAL) if b != bd.ALL else real(k, b)


RUN_FAULTS = (                                                      # (弄错了什么, 怎么弄错, 该抓住的那一条)
    ("只弄偏了策略看到的", blur("measure", _true_measure(False)), "两次停想挪多少"), ("只弄偏了策略看到的，记的却是应该看到的", blur("measure", _true_measure(True)), "两次停想挪多少"),
    ("只弄偏了对准看到的", blur("dress", lambda real: lambda self, f: al.Align.dress(self, f)), "喂的五样"), ("每一帧重新抽方向", blur("seen", _redraw), "量的时候看到的"),
    ("两边都没有弄偏，记的却说偏了", lambda: _nowhere(bl.Blur), "两次停想挪多少"), ("策略看到的和对准看到的方向相反", blur("dress", _apart), "喂的五样"),
    ("方向反了", vector(lambda real: lambda *a: [[-x, -y] for x, y in real(*a)]), "七样各偏多少"), ("几样东西偏成同一个方向", vector(lambda real: lambda *a: [real(*a)[0] if any(v) else v for v in real(*a)]), "七样各偏多少"),
    ("同一件设施的标记点偏得不一样", lambda: mock.patch.object(bl, "OWNER", [0, 0, 1, 0, 1, 2, 2]), "喂的五样"), ("手也弄偏了", blur("seen", _also("eef_pos", slice(0, 2), lambda self: self.bias[self.thing])), "喂的五样"),
    ("东西的高度也弄偏了", blur("seen", _also("obj_pos", (slice(None), 2), lambda self: 0.01)), "量的时候看到的"), ("标记点的高度也弄偏了", blur("seen", _also("site_pos", (slice(None), 2), lambda self: 0.01)), "喂的五样"),
    ("毫米当成厘米", vector(lambda real: lambda k, e, b, mm: real(k, e, b, 10 * mm)), "七样各偏多少"), ("“只偏一端”把另一端也弄偏了", lambda: mock.patch.object(bd, "which", _other_end(bd.which)), "七样各偏多少"),
    ("某一格的档位，跑的和记的一起弄错", lambda: mock.patch.object(bd, "task", _level(bd.task)), "七样各偏多少"), ("某一格哪一端看偏，跑的和记的一起弄错", lambda: mock.patch.object(bd, "task", _whose(bd.task)), "七样各偏多少"),
    ("哪样东西弄错：碗和奶酪的偏对调，记的也对调", vector(lambda real: lambda *a: [real(*a)[i] for i in (1, 0, 2, 3, 4, 5, 6)]), "七样各偏多少"), ("真的用的和记下的看到的不同", blur("measure", _other), "两次停想挪多少"),
    ("把真状态也改了", blur("seen", _in_place), "真的历史"), ("偏 0 的也偏了一点", vector(lambda real: lambda k, e, b, mm: real(k, e, b, mm or 0.001)), "偏 0 和 J 逐位相同"))


def run_fault(i):
    """第 i 种 → (抓住的是哪几条, 核没核全)。每个编号都要抓住才算。"""
    name, patch, rule = RUN_FAULTS[i]
    out, full = [], True
    with patch():
        made = {x: runs(*x, make=lambda *a: bd.task(*a)) for x in FEW}
    for x in FEW:
        rules, enough, _ = audit(*x, made[x], controls(*x))
        out.append(rules)
        full = full and enough
    return set.intersection(*out), set.union(*out), full


# ======================================================================
# 记录被改了
# ======================================================================
def _copy(rec):
    return {k: v.copy() if isinstance(v, np.ndarray) else json.loads(json.dumps(v)) for k, v in rec.items()}


def data_faults():
    """[(弄错了什么, 哪个编号, 改哪几格（None 是全部）, 怎么改, 该抓住的, 改 J 的还是 K 的)]"""
    tiny = lambda v: np.nextafter(v, np.inf)

    def put(key, at, how=tiny):
        return lambda r: r[key].__setitem__(at, how(r[key][at]))
    held = lambda r: np.flatnonzero(r["held"] > 0)
    act = lambda r: np.flatnonzero(r["held"] == 0)
    meta = lambda f: lambda r: f(r["meta"])
    want = lambda i: lambda m: m["moves"][i]["want"].__setitem__(0, m["moves"][i]["want"][0] + 1e-11)
    zero, one_ = ["here_all0"], ["here_all15"]
    return (
        ("停步的占位误填成 0", (9, 3), None, lambda r: r["action_policy"].__setitem__(held(r)[3], 0), "非有限数"), ("停步的占位只有一格不是 NaN", (9, 3), None, lambda r: r["action_policy"].__setitem__((held(r)[3], 2), 0), "非有限数"),
        ("执行的步误填成 NaN", (9, 3), None, lambda r: r["action_policy"].__setitem__(act(r)[4], np.nan), "非有限数"), ("实发的命令里有 NaN", (9, 3), None, lambda r: r["action_cmd"].__setitem__((act(r)[4], 1), np.nan), "非有限数"), ("喂的里有 NaN", (9, 3), None, lambda r: r["fed_sites"].__setitem__((0, 0, 0, 0), np.nan), "非有限数"),
        ("起始时一样东西差末位", (7, 3), None, put("state_obj_pos", (0, 2, 0)), "起始状态"), ("起始时看不见的速度差末位", (7, 3), None, put("flat", (0, 60)), "起始状态"), ("爪子的内部目标差末位", (7, 3), None, put("gripper_action_start", 0), "起始状态"),
        ("随机流有一次不同", (1, 3), one_, meta(lambda m: m["samples"][2].update(noise="x")), "随机流"), ("第几次采样对，任务步不对", (1, 3), one_, meta(lambda m: m["samples"][2].update(task=m["samples"][2]["task"] + 1)), "随机流"),
        ("偏 0 的差末位", (1, 3), zero, put("state_eef_pos", (9, 1)), "偏 0 和 J 逐位相同"), ("偏 0 的 0 变成 −0", (1, 3), zero, put("state_fixture_qpos", (9, 1), lambda v: -v), "偏 0 和 J 逐位相同"), ("偏 0 的换成 float32", (1, 3), zero, lambda r: r.update(cap_q=r["cap_q"].astype(np.float32)), "偏 0 和 J 逐位相同"),
        ("偏 0 的多出一列", (1, 3), zero, lambda r: r.update(别的=np.zeros(3)), "偏 0 和 J 逐位相同"), ("偏 0 的说明里有一项不同", (1, 3), zero, meta(lambda m: m.update(finish="x")), "偏 0 和 J 逐位相同"),
        ("记的偏差末位", (2, 3), one_, meta(lambda m: m["bias"][2].__setitem__(0, float(tiny(m["bias"][2][0])))), "七样各偏多少"), ("没有记偏了多少", (2, 3), one_, meta(lambda m: m.pop("bias")), "七样各偏多少"),
        ("记的看到的差末位", (2, 3), one_, meta(lambda m: m["looks"][-1]["seen"].__setitem__(1, float(tiny(m["looks"][-1]["seen"][1])))), "量的时候看到的"), ("记的真的差末位", (2, 3), one_, meta(lambda m: m["looks"][0]["real"].__setitem__(1, float(tiny(m["looks"][0]["real"][1])))), "量的时候看到的"), ("少记了一次量", (2, 3), one_, meta(lambda m: m["looks"].pop()), "量的时候看到的"),
        ("第一次想挪的差 1e-11 米", (7, 3), one_, meta(want(0)), "两次停想挪多少"), ("第二次想挪的差 1e-11 米", (7, 3), one_, meta(want(1)), "两次停想挪多少"),
        ("记下的真的历史", (7, 3), None, meta(lambda m: m["feeds"][3].update(hist="x")), "真的历史"), ("喂的手", (7, 3), None, meta(lambda m: m["feeds"][3].update(proprio="x")), "喂的五样"), ("喂的标记点差末位", (1, 3), None, put("fed_sites", (2, 1, 4, 0), lambda v: np.nextafter(v, np.float32(np.inf))), "喂的五样"), ("喂的朝向、名字（只在摘要里）", (1, 3), None, meta(lambda m: m["feeds"][1].update(objects="x")), "喂的五样"),
        ("停了几步记错", (9, 3), None, meta(lambda m: m["moves"][0].update(held=m["moves"][0]["held"] + 1)), "挪手的账"), ("挪手的时候爪子发了命令", (9, 3), None, lambda r: r["action_cmd"].__setitem__((2, 6), -1.0), "挪手的账"), ("谓词改了一步", (9, 3), None, lambda r: r["own"].__setitem__(act(r)[3], 1 - r["own"][act(r)[3]]), "自己前后"),
        ("挪的方向和 J 不同", (9, 6), ["goal_all10"], meta(lambda m: m["placed"]["offset"].__setitem__(0, m["placed"]["offset"][0] + 1e-9)), "摆场景"),
        ("对照拿成了下一个编号的", (9, 3), "goal_now", lambda r: r["meta"].update(episode=4, seed=309004, start=4), "对照"), ("对照拿错了场景", (9, 3), "goal_now", lambda r: r["meta"].update(layout="here"), "对照"), ("对照拿错了做法", (9, 3), "goal_now", lambda r: r["meta"].update(way="stop"), "对照"), ("对照只有挪不成的说明", (9, 3), "goal_now", lambda r: r["meta"].update(nowhere=True), "对照"))


def data_fault(i):
    name, x, cells, f, rule = data_faults()[i]
    K, J = dict(good(*x)), dict(controls(*x))
    if isinstance(cells, str):
        path = next(y[NOW] for y in plan()[x] if f"{y['layout']}_now" == cells)
        J[path] = _copy(J[path])
        f(J[path])
    else:
        for y in plan()[x]:
            if cells is None or y["cell"] in cells:
                K[y["file"]] = _copy(K[y["file"]])
                f(K[y["file"]])
    rules, enough, _ = audit(*x, K, J)
    return rules, enough


def do(job):
    kind, x = job
    return {"clean": clean, "zeros": zeros, "line": on_the_line, "count": lambda _: counting(), "run": run_fault, "data": data_fault}[kind](x)


def items(jobs=None):
    """→ [(名称, 过不过, 看到了什么)]。"""
    todo = [*(("clean", x) for x in EXAMPLES), *(("zeros", k) for k in ad.INSTR), *(("line", x) for x in ON_LINE), ("count", 0), *(("run", i) for i in range(len(RUN_FAULTS))), *(("data", i) for i in range(len(data_faults())))]
    with Pool(jobs or min(14, os.cpu_count()), initializer=asyn.syn._threads) as pool:
        got = pool.map(do, todo, chunksize=1)
    by = {}
    for (kind, _), y in zip(todo, got):
        by.setdefault(kind, []).append(y)
    out, flat = [], lambda v: [y for x in v for y in x]
    c, z = flat(by["clean"]), flat(by["zeros"])
    out.append(("每一格都跑一遍", not c, f"{len(EXAMPLES)} 个编号，登记要跑的每一格都齐，照正式的核法核，每一条都核全；有问题的 {len(c)} 个 {c[:2] or ''}"))
    out.append(("偏 0 和 J 逐位相同", not z, f"四条指令、三种场景、各 6 个编号；有问题的 {len(z)} 个 {z[:2] or ''}"))
    out.append(("下界正好等于线", all(hit and not wrong for hit, wrong, _ in by["line"]), "正好等于线算没过。" + "；".join(f"线 {line}、{len(ks)} 条各 {n} 个：压在线上的 {hit} 批，精确分数判反 {wrong} 批，浮点数判反 {flip} 批" for (line, n, ks), (hit, wrong, flip) in zip(ON_LINE, by["line"]))))
    out.append(("数法", not by["count"][0], f"{counting.__doc__}有问题的 {len(by['count'][0])} 个 {by['count'][0][:3] or ''}"))
    miss = [n for (n, _, rule), (each, _, _) in zip(RUN_FAULTS, by["run"]) if rule not in each]
    short = [n for (n, *_), (_, _, full) in zip(RUN_FAULTS, by["run"]) if not full]
    out.append(("跑的时候就弄错，每一格一起错", not miss and not short, f"{len(RUN_FAULTS)} 种，该抓的那一条没抓住的 {miss or 0}，因此少核的 {short or 0}。各由哪几条抓住：" + "；".join(f"{n} → {' + '.join(sorted(e)) or '没有'}" for (n, *_), (_, e, _) in zip(RUN_FAULTS, by["run"]))))
    F = data_faults()
    miss, short = [f[0] for f, (rules, _) in zip(F, by["data"]) if f[4] not in rules], [f[0] for f, (_, full) in zip(F, by["data"]) if not full]
    out.append(("记录被改了", not miss and not short, f"{len(F)} 种，该抓的那一条没抓住的 {miss or 0}，因此少核的 {short or 0}。各由哪几条抓住：" + "；".join(f"{f[0]} → {' + '.join(sorted(rules)) or '没有'}" for f, (rules, _) in zip(F, by["data"]))))
    return out


def main():
    res = items()
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"K 的合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
