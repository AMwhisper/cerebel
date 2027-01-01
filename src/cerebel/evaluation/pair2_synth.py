"""碗也靠看第二版（Y2）的合成检查，和开跑以前的离线对一遍。不开仿真，不载入看图模型和策略。假世界、假跟踪、没有变的手算例都是 Y 的 pair_synth.py 另载一份，接线、统计、复算脚本换成第二版的，打分的开关开着。三样：
  手算例    Y 的照走一遍，它们管开关关着的时候；另加两个开关打开以后的，和走满 60 轮的宽线
  故意弄错  Y 第 8 节第 10 条的每一种，“没见过的没扣”那一种反过来，扣了才是错；另加设计第 6 节写的那几种。记下是哪一条抓住的，跑到报错的不算抓住
  假批次    照第二版的清单从头走一遍，核对、重放、复算、关一、报表全过，再弄坏几样都要停下
offline(…)：拿 Y 存下的圈、深度、手，走真的那份眼睛的代码（只有跟踪和找名字换成照存下的放），两个开关都关要和 Y 存下的逐位相同，打分开着要正好数出设计第 2 节那张表。
"""
import contextlib
import io
import json
import shutil
import tempfile
import time
import types
from functools import partial
from multiprocessing import Pool, get_context
from pathlib import Path
from types import SimpleNamespace as Sp

import numpy as np

from cerebel.evaluation import pair_synth as old
from cerebel.evaluation.pair2_design import Y2 as yd
from cerebel.evaluation.pair2_own import own
from cerebel.evaluation.pair2_run import R as yr
from cerebel.evaluation.pair2_stats import T as yt
from cerebel.perception import look, pair, pair_look, place
from cerebel.perception.place import FRESH

HERE = Path(__file__).resolve().parents[3] / "scripts"
OTHER = HERE / "gen2_pair2_recount.py"
S = own(old, lines=(("from cerebel.evaluation import pair_design as yd\n", "from cerebel.evaluation.pair2_design import Y2 as yd\n"), ("from cerebel.evaluation import pair_run as yr\n", "from cerebel.evaluation.pair2_run import R as yr\n"), ("from cerebel.evaluation import pair_stats as yt\n", "from cerebel.evaluation.pair2_stats import T as yt\n"), ('"scripts/gen2_pair_recount.py"', '"scripts/gen2_pair2_recount.py"'), ("    bad = other.eyes_differ(z, *other.eyes(z))\n", "    bad = other.eyes_differ(z, *other.eyes(z))[0]\n")))
ss, script, twisted, poke, pretend, egg, AFAR = S.ss, S.script, S.twisted, S.poke, S.pretend, S.egg, S.AFAR


class Fake(S.Fake):
    """眼睛那一头打分的开关开着。"""

    def __init__(self, Eye, tricks=(None, None)):
        super().__init__(Eye, tricks)
        self.eye.whole, self.hello = True, self.hello | {"whole": True}


DRAG, WINK = 941, 942                                               # 941：碗放到盘子上以后看不见十三张，这期间被带到六厘米外，像 Y 的去抓的路上碗滑开 828；942：快要报的时候盘子看不见九张，报的那一步往前 12 步不是步步新看清
_odd = S.odd


def odd(t):
    o = _odd(t)
    if t["episode"] in (DRAG, WINK):                                # 别的花样都不要，只看这一样
        o = Sp(plan=ss.Plan(), bump=False, slip=False, touch=False, fussy=False, push=0.0, tip=0.0, trick=((0, "dark", 102) if t["episode"] == DRAG else (1, "blink", 100)) if t["arm"] == yd.PAIR else None)
    return o


class Ground(S.Ground):
    def push(self, s):
        super().push(s)
        if self.t["episode"] == DRAG and self.t["arm"] == yd.PAIR and self.down is not None and self.down + 6 <= s < self.down + 12:
            self.bowl = self.bowl + [0.01, 0, 0]


vars(S).update(Fake=Fake, odd=odd, Ground=Ground, run_script=lambda: Sp(**{k: getattr(run_script(), k) for k in ("alike", "quiet_enough")}, settled=script(HERE / "gen2_pair.py").settled))


def run_script():
    return script(HERE / "gen2_pair2.py")


# ======================================================================
# 手算例
# ======================================================================
def seen(*views):
    """S.seen，打分的开关开着。"""
    s, out = pair.One(S.world().lens, pair.Hand([[v["下"], v["上"]] for v in S.HAND["外框"].values()]), S.fake_places()["c"][0], True), []
    for n, (ring, depth, wide, hand) in enumerate(views):
        m, p, gone = s.clean(ring, depth, hand)
        out.append((s.look(n, FRESH, m, p, wide, hand), 1000 * (s.pos - S.BOWL0)))
    return out


def by_hand():
    """→ [(项, 对不对, 说明)]。前面是 Y 的，后面是第二版多的。"""
    out = S.by_hand()
    add = lambda name, ok, text="": out.append((name, bool(ok), str(text)))
    w, whole = S.world(), (*egg(), True, AFAR)
    box = pair.Hand([[[-1] * 3, [1] * 3]] * 3)
    m = pair.Mould(w.lens, *pair.One(w.lens, box, (0, 0, 0)).clean(*egg(), AFAR)[:2])
    q = m.x[np.isfinite(m.facing[..., 0])][::10]
    back, wide = q - 12 * np.asarray(w.lens.mat)[:, 2], q + 300 * np.asarray(w.lens.mat)[:, 0]      # 远 12 毫米：没见过的；挪到圈外：没有对应的
    m.whole = True
    got = [m.score(np.r_[q[:a], back[:b], wide[:c]], np.zeros(3), np.eye(3)) for a, b, c in ((60, 40, 0), (60, 0, 40), (59, 41, 0), (29, 71, 0), (0, 50, 50))]
    add("打分的开关开着：几成 = 对得上的 ÷ 全部。六十个对得上、四十个没见过是六成，不是十成；四十个在圈外也是六成；二十九个照实是 0.29，不记 0；没见过的占几成照旧另报", [round(v, 9) for v, _ in got] == [0.6, 0.6, 0.59, 0.29, 0.0] and [round(v, 9) for _, v in got] == [0.4, 0.0, 0.41, 0.71, 0.5], got)
    a = seen(whole, *((*egg((0, 0, 0), (0, v, 0)), True, AFAR) for v in range(5, 71, 5)))
    b = S.seen(whole, *((*egg((0, 0, 0), (0, v, 0)), True, AFAR) for v in range(5, 71, 5)))
    add("慢慢歪到 70 度，翻出没见过的一面：开关开着，几成比关着的低，正好差在分母上", all(0 < g["fit"] < h[3]["fit"] and abs(g["fit"] - h[3]["fit"] * (1 - h[3]["unseen"])) < 1e-9 for (g, _), h in list(zip(a, b))[8:] if h[3]["start"] == g["start"] == 0 and h[3]["unseen"] > 0 and np.allclose(g["move"], h[3]["move"])) and a[-1][0]["unseen"] > 0.02, [round(g["fit"], 3) for g, _ in a[1:]])
    ring, depth = egg()
    a = seen(whole, (ring, np.where(ring, depth + 0.05, 0).astype(np.float32), False, AFAR))
    add("整个圈落到后面 5 厘米的东西上：几成照实存，不到六成，没对上，位置留着", a[1][0]["kind"] == 4 and a[1][0]["fit"] < 0.6 and np.abs(a[1][1]).max() < 1e-9, a[1][0]["three"])
    # 规则乙
    drop, on = (lambda n: 1.0 if 5 <= n < 40 else -1.0), lambda far, back=999: lambda n: (S.ON + [far if 48 <= n < back else 0, 0, 0]) if n >= 40 else S.LOW + [0, 0, 0.05 if n >= 20 else 0.0]
    dark = lambda m, j: 4 if j == 0 and 46 <= m <= 54 else 0
    say = lambda f, near, kinds=dark: (lambda r: (r["event"]["kind"], r["event"]["step"], r["rule"].rows))(yr.play(ss.kit_of(ss.Claws(drop)), yd.task(yd.MAIN if near else yd.OLD, yd.HERE, yd.PAIR, 900), yr.Tape(tape(f), S.told(325, kinds, lambda m: m + 1, lambda m, i: f(m) if i == 0 else S.PLATE0)), ss.SPEC, ss.CTL, ss.TEXT, yr.Places(S.fake_places())))

    def tape(f):
        return [{"obj_pos": np.array([f(n), [0, 0.2, 0.9], [-0.2, 0, 0.9], S.PLATE0], float), "obj_quat": np.tile([0.0, 0, 0, 1], (4, 1)), "site_pos": np.zeros((7, 3)), "fixture_qpos": np.zeros(4), "eef_pos": np.array(f(n)) + [0, 0, 0.005], "eef_quat": np.array([1.0, 0, 0, 0]), "gripper_qpos": np.array([0.01, -0.01])} for n in range(325)]
    off, new = say(on(0.06), False), say(on(0.06), True)
    add("第 46～54 张没看清，碗第 48 步起已经在 7 厘米外：第 56 步新看清的到手，照 Y 当场就报；第二版不报，走满 300 步", off[:2] == ("放好了", 56) and new[:2] == ("没报", 300) and not new[2][56][0], (off[:2], new[:2]))
    back = say(on(0.06, 57), True)
    add("同样，碗第 57 步又回到盘子上：数没有清零，第 58 步看到就报", back[:2] == ("放好了", 58) and [back[2][n][2] for n in (56, 57, 58)] == [14, 15, 16], (back[:2], [back[2][n][:3] for n in (55, 56, 57, 58)]))
    both = [say(on(0.0), v, lambda m, j: 0)[:2] for v in (False, True)]
    add("一直在盘子上的：两种报在同一步", both == [("放好了", 54)] * 2, both)
    out += [(f"宽线 · {a}", b, c) for a, b, c in lines_(script(OTHER))]
    return out


def lines_(other):
    """复算脚本的那几条线：拿一局假的，两边改成同一张走满 60 轮，再把存下的一边挪一点 → [(项, 对不对, 说明)]。"""
    rec = S.one(yd.task(yd.MAIN, yd.HERE, yd.PAIR, 901), yd.OUT)[0]
    m, arrive = other.eyes(rec)
    k, out = 30, []                                                 # 第 30 张，只试了起点一

    def case(full, change, real=None):
        """full：哪几个起点两边都走满；change(存下的那一份)。→ (不同的栏, 用了宽线的栏)。"""
        z, mine = {a: np.array(b) for a, b in rec.items() if a != "meta"}, {w: {a: np.array(b) for a, b in v.items()} for w, v in m.items()}
        for j in full:
            z["bowl_rounds"][k, j] = mine["bowl"]["rounds"][k, j] = 60
        if 1 in full:                                               # 起点二也试过：两边同一个数
            z["bowl_three"][k, 1] = mine["bowl"]["three"][k, 1] = 0.5
        if real is not None:                                        # 把真的摆到离得正好 real 毫米的地方
            z["bowl_real"][k] = mine["bowl"]["pos"][k] - np.array([real / 1000, 0, 0])
        change(z)
        bad, used, _ = other.eyes_differ(z, mine, arrive)
        return bad, sorted(u[2] for u in used)
    plus = lambda c, v, *j: lambda z: z[f"bowl_{c}"].__setitem__((k, *j), z[f"bowl_{c}"][(k, *j)] + v)
    for say, got, want in (("当选的起点两边都走满，位置差 0.04 毫米：放行，逐张记下", case([0], plus("pos", 4e-5, 0)), ([], ["pos"])), ("差 0.06 毫米：不过", case([0], plus("pos", 6e-5, 0)), (["bowl_pos"], [])), ("没走满，差 0.002 毫米：不过", case([], plus("pos", 2e-6, 0)), (["bowl_pos"], [])),
                           ("当选的没走满，别的起点走满了，差 0.002 毫米：不过", case([1], plus("pos", 2e-6, 0)), (["bowl_pos"], [])), ("平移、转角、几成、没见过的占几成：都只给当选的走满的", [case([0], f) for f in (plus("move", 0.04, 1), plus("turn", 4e-4, 0, 1), plus("fit", 0.005), plus("unseen", 0.005))], [([], ["move"]), ([], ["turn"]), ([], ["fit"]), ([], ["unseen"])]),
                           ("同样四样，当选的没走满、别的走满了：都不过", [case([1], f)[0] for f in (plus("move", 0.04, 1), plus("turn", 4e-4, 0, 1), plus("fit", 0.005), plus("unseen", 0.005))], [["bowl_move"], ["bowl_turn"], ["bowl_fit"], ["bowl_unseen"]]),
                           ("转角差 6e-4（离中心 100 毫米处 0.06 毫米）、几成差 0.02、没见过的差 0.02：走满了也不过", [case([0], f)[0] for f in (plus("turn", 6e-4, 0, 1), plus("fit", 0.02), plus("unseen", 0.02))], [["bowl_turn"], ["bowl_fit"], ["bowl_unseen"]]),
                           ("三个起点各几成：只宽走满的那一个数", [case([1], plus("three", 0.005, 1)), case([1], plus("three", 0.005, 0))], [([], ["three"]), (["bowl_three"], [])]), ("走满了，位置只差 0.02 毫米，可是一边 9.99、一边 10.01：不过", case([0], plus("pos", 2e-5, 0), 9.99), (["bowl 超没超过 10 毫米"], ["pos"])),
                           ("走满了，状态、起点、轮数差一张照样不过", [case([0], f)[0] for f in (lambda z: z["bowl_why"].__setitem__(k, 4), lambda z: z["bowl_start"].__setitem__(k, 1), lambda z: z["bowl_rounds"].__setitem__((k, 1), 3))], [["bowl_why"], ["bowl_start"], ["bowl_rounds"]]), ("走满了，一边是空值：不过", case([0], lambda z: z["bowl_fit"].__setitem__(k, np.nan))[0], ["bowl_fit"])):
        out.append((say, got == want, got))
    return out


# ======================================================================
# 故意弄错
# ======================================================================
TODO = []


def several(mod, *pairs):
    """同 twisted，一次改几处。"""
    text, m = Path(mod.__file__).read_text(), types.ModuleType(mod.__name__ + "_twisted")
    for a, b in pairs:
        if text.count(a) != 1:
            raise ValueError(f"“{a}”出现了 {text.count(a)} 次")
        text = text.replace(a, b)
    m.__file__ = mod.__file__
    exec(compile(text, mod.__file__, "exec"), vars(m))
    return m


def sunk(shot, part):
    """圈不变，按列从左往右数 part 那么多的像素，里面换成后面 5 厘米的东西。"""
    ring, depth = (np.array(v) for v in shot)
    col = np.nonzero(ring)[1]
    far = ring & (np.arange(ring.shape[1]) < np.quantile(col, part))
    depth[far] += 0.05
    return ring, depth


def tried(i):
    what, f, want = TODO[i]
    try:
        got = f()
    except Exception as e:                                          # 跑到报错的不算抓住
        return what, f"报错了，不算：{type(e).__name__} {e}"[:160], False
    return what, "、".join(sorted(got)) or "没有响", any(g.startswith(want) for g in got) if want else not got


def checker(a, b):
    """弄错的是复算脚本自己：改一处，宽线那几条手算例，再加一局有没对上的、本来全对的，有没有一样露出来。"""
    bad = twisted(script(OTHER), a, b)
    bad.T_.update(script(OTHER).T_)
    wrong = {f"宽线 · {name}" for name, ok, _ in lines_(bad) if not ok}
    t = yd.task(yd.MAIN, yd.HERE, yd.PAIR, next(e for e in range(902, 940) if e % 17 == 11 and e % 40 != 20))
    rec = S.one(t, yd.OUT)[0]
    return wrong | ({f"把对的说成不对（{'、'.join(bad.eyes_differ(rec, *bad.eyes(rec))[0][:2])}）"} if bad.eyes_differ(rec, *bad.eyes(rec))[0] else set())


def faults(n_jobs=12):
    """→ [(弄错了什么, 抓住它的几条, 抓住没有)]。先拿没弄错的走一遍，一条都不许响。"""
    TODO.clear()
    T = lambda c, w, e, b=yd.MAIN: yd.task(b, c, w, e)
    add = lambda what, f, want: TODO.append((what, f, want))
    with tempfile.TemporaryDirectory() as base:
        for c in (yd.MUG, yd.MOVED):                                # 滑的向量从同编号的开局就挪·真值读：先备好登记的那一项
            for e in range(900, 945):
                p = Path(base) / f"main/steps/{c}_truth_ep{e:03d}.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez(p, meta=np.array(json.dumps({"placed": Ground(T(c, yd.TRUTH, e)).placed})))
        go = lambda t, how=S.PLAIN, **kw: S.one(t, base, how, **kw)[0]
        check = lambda rec, t, **kw: S.inspect_(rec, t, base, **kw)
        A, R_, L, I, G = T(yd.HERE, yd.PAIR, 901), T(yd.REACH, yd.PAIR, 901), T(yd.SLIDE, yd.PAIR, 901), T(yd.HERE, yd.IDEAL, 901), T(yd.HERE, yd.PAIR, DRAG)
        H_, D1, X1, D2, X2 = (T(yd.HERE, yd.PAIR, next(e for e in range(902, 940) if e % 17 == k and e % 40 != 20)) for k in (3, 11, 15, 13, 7))      # 圈到手上、碗看不见九张、圈里混进手、盘子看不见、盘子圈到碗上
        B, M, O = T(yd.MUG, yd.TRUTH, 903), T(yd.MOVED, yd.TRUTH, 903), T(yd.MOVED, yd.TRUTH, 803, yd.OLD)
        for t in (A, R_, L, I, G, H_, D1, X1, D2, X2, B, M, T(yd.MUG, yd.PAIR, 904), T(yd.MOVED, yd.PAIR, 905), T(yd.REACH, yd.IDEAL, 906), T(yd.SLIDE, yd.IDEAL, 920), T(yd.HERE, yd.PAIR, 902, "gone_bowl"), T(yd.HERE, yd.PAIR, 902, "gone_plate"), T(yd.HERE, yd.PAIR, 900, "none_bowl"), T(yd.HERE, yd.PAIR, 900, "none_plate")):
            add(f"什么都没弄错（{t['batch']} {t['cell']} {t['arm']} {t['episode']}）：一条都不许响", lambda t=t: check(go(t), t, here=go(T(yd.HERE, yd.TRUTH, t["episode"])) if t["cell"] in (yd.MUG, yd.MOVED) else None), None)
        add("什么都没弄错（老编号和 Y 的）：一条都不许响", lambda: check(go(O), O, old=go(O)), None)
        fed = T(yd.REACH, yd.FED, 903, yd.CHECK)
        add("什么都没弄错（喂真值的和真值那支）：一条都不许响", lambda: check(go(fed), fed, truth=go(T(yd.REACH, yd.TRUTH, 903))), None)
        runs = lambda *p: lambda: {"run": twisted(yr, *p)}
        form = lambda *p: lambda: {"form": twisted(pair, *p)}
        eye = lambda *p: lambda: {"seen": twisted(pair_look, *p)}

        def wrong(what, t, how, want, **kw):
            def f():
                h = how()
                if "run" in h:
                    h["run"].yd = yd                                # 改过的那一份也要认第二版的清单
                bad = S.build(**({"run": yr} | h))
                return check(go(t, bad, **kw), t, how=bad)
            add(what, f, want)
        turned = lambda form_, eggs=None: S.turned_over(form_, eggs)
        # 第二版的
        add("什么都没弄错（碗慢慢歪到 70 度，翻出没见过的一面）：一条都不许响", lambda: turned(pair), None)
        add("没见过的又扣了（照 Y 的老规矩打分）", lambda: turned(form("        if self.whole:\n", "        if False:\n")()["form"]), "复算")
        add("没有对应的没进分母", lambda: turned(form("            return hit / len(q), float(unseen.mean())\n", "            return hit / max(int((np.isfinite(e) | unseen).sum()), 1), float(unseen.mean())\n")()["form"]), "复算")
        few = [egg(), sunk(egg(), 0.8), egg()]                      # 第 1 张圈里八成是后面 5 厘米的东西：对得上的不到三成
        add("什么都没弄错（圈里八成是后面的东西，几成不到三成）：一条都不许响", lambda: turned(pair, few), None)
        add("不到三成的又记成 0", lambda: turned(form("            return hit / len(q), float(unseen.mean())\n", "            return hit / len(q) if hit >= SOME * len(q) else 0.0, float(unseen.mean())\n")()["form"], few), "复算")
        wrong("规则乙报的那一步不查区域", G, runs('    if t.get("near"):\n', "    if False:\n"), "复算（报的事")
        wrong("报的那一步拿上一份查，不是最新那一份", G, runs("good and self.near(state))", "good and self.last[-1])"), "复算（报的事")
        wrong("区域不成立就把数清零", G, runs("        return super().push(state, grip, new, good and self.near(state))\n", "        out = super().push(state, grip, new, good and self.near(state))\n        if not self.near(state):\n            self.count = 0\n            self.rows[-1] = (*self.rows[-1][:2], 0, False)\n        return out\n"), "复算")
        wrong("报的那一步查的是手补过的碗（张爪以后还接着补，两份才会不一样）", G, lambda: {"run": several(yr, ("c <= self.n - 1 and not self.opened", "c <= self.n - 1"), ("good and self.near(state))", 'good and self.near({"obj_pos": self.given()}))'), ("        rule = Near(*rows)\n", "        rule = Near(*rows)\n        rule.given = lambda: feed.kept[-1][0]\n"))}, "复算")
        add("老编号也开着规则乙的新开关", lambda: check(go(O | {"near": True}), O, old=go(O), replayed=False), "齐全")
        add("眼睛那边打分的开关没开", lambda: check(poke(go(A), lambda r: r["meta"]["eye"].pop("whole")), A, replayed=False), "齐全")
        # 弄错的是核对那一边
        add("什么都没弄错（复算脚本的宽线、逐张核）：一条都不许响", lambda: checker("def eyes_differ(", "def eyes_differ("), None)
        add("核对弄错：宽线用到了没走满的那个起点上", lambda: checker("& ran[rows, np.maximum(s, 0)]", "& (s >= 0)"), "宽线 · 没走满")
        add("核对弄错：当选的没走满、别的起点走满了，也给宽线", lambda: checker("& ran[rows, np.maximum(s, 0)]", "& ran.any(1)"), "宽线 · 当选的没走满")
        add("核对弄错：三个起点各几成，走满一个就三个都宽", lambda: checker("ok, far = ran & (d <= most)", "ok, far = ran.any(1)[:, None] & (d <= most)"), "宽线 · 三个起点")
        add("核对弄错：不查是不是两边都超过 10 毫米", lambda: checker("bad += [] if np.array_equal(over[0][fits], over[1][fits]) else", "bad += [] if True else"), "宽线 · 走满了，位置只差 0.02")
        add("核对弄错：一张的姿态从没对上的那一张取", lambda: checker('t, q, hand0 = z[f"{w}_move"][well], quat_of(z[f"{w}_turn"][well].astype(float)), z["eye_hand"][well]', 't, q, hand0 = z[f"{w}_move"][k - 1], quat_of(z[f"{w}_turn"][k - 1].astype(float)), z["eye_hand"][k - 1]'), "把对的说成不对")
        # Y 第 8 节第 10 条的别的每一种
        wrong("参考点没跟着转", A, form("self.model.o + t + R @ self.c", "self.model.o + t + self.c"), "复算")
        add("碗、盘子的参考点弄反", lambda: check(go(A, centres=S.fake_places()["c"][::-1]), A), "复算")
        wrong("手的点没去", X1, form("            inside |= ((u >= low) & (u <= high)).all(1)\n", "            pass\n"), "复算")
        wrong("手的位姿用了下一张的", X1, runs("self.link.see(rgb, depth, state)", 'self.link.see(rgb, depth, state | {"eef_pos": state["eef_pos"] + [0.0, 0.0, 0.005]})'), "复算")
        add("圈外的也当没见过的数了", lambda: turned(form("ok & (far >= NEAR ** 2) & behind", "~ok | (far >= NEAR ** 2) & behind")()["form"]), "复算")
        wrong("补的时候搬了盘子", L, runs("if i == 0 and self.held():", "if self.held():"), "复算")
        wrong("张爪以后还在搬", A, runs("c <= self.n - 1 and not self.opened", "c <= self.n - 1"), "复算")
        wrong("搬的时候从错的那一张算起", A, runs('self.hands[x["of"]]', 'self.hands[max(x["of"] - 1, 0)]'), "复算")
        wrong("转角没去掉", A, runs("times(tilt(axis), self.places.Q0[i])", "times(times(tilt(axis), [0.0, 0.0, 0.1, 0.995]), self.places.Q0[i])"), "复算")
        wrong("别的东西漏了真值", A, runs(" | {k: v.copy() for k, v in self.places.old.items()}", ' | {k: v.copy() for k, v in self.places.old.items() if k != "site_pos"}'), "收到的")
        wrong("奶酪漏了真值", A, runs("        self.plain = {\"obj_pos\": plain}\n", "        out[\"obj_pos\"][1] = state[\"obj_pos\"][1]\n        self.plain = {\"obj_pos\": plain}\n"), "收到的")
        wrong("完美的眼睛读了真的开度", I, runs(" | {k: v.copy() for k, v in self.places.old.items()}", ' | {k: v.copy() for k, v in self.places.old.items() if k != "fixture_qpos"}'), "收到的")
        wrong("规则乙看了手补过的碗", A, runs('self.plain = {"obj_pos": plain}', 'self.plain = {"obj_pos": out["obj_pos"]}'), "复算")
        wrong("补和停用了场景认的拿起来", A, runs("feed.lifted = lambda: mid.changed", "feed.lifted = lambda: getattr(env, 'lift', None)"), "复算")
        add("滑盘子用了中间层认的拿起来", lambda: check(go(L, late=1), L), "滑")
        # 另加几种，照 Y
        wrong("模板用了第 1 张", A, form("        if n == 0:\n", "        if n <= 1:\n"), "复算")
        jump = [egg(), S.dirty(egg((10, 0, 0))), egg()]
        add("什么都没弄错（圈里混进一多半别的，没对上）：一条都不许响", lambda: turned(pair, jump), None)
        add("没对上也改了位置", lambda: turned(form("        if kind == FIT:\n            self.keep(t, R, pose)\n        return", "        self.keep(t, R, pose)\n        return")()["form"], jump), "复算")
        wrong("不试跟着手动的", D1, form("if best[2] < GOOD:", "if False:"), "复算")
        wrong("见过最大的算了没去手的", X1, eye("count, area = len(points), float((np.asarray(depth)[m]", "count, area = len(points), float((np.asarray(depth)[ring]"), "复算")
        wrong("碗找到了，盘子也跟着重新起步", D1, eye("            if due[i]:\n", "            if any(due):\n"), "复算")
        wrong("早到一步", A, runs('self.reports[self.k + 1]["a"] <= n:', 'self.reports[self.k + 1]["a"] <= n + 1:'), "复算")
        wrong("晚到一步", A, runs('self.reports[self.k + 1]["a"] <= n:', 'self.reports[self.k + 1]["a"] < n:'), "复算")
        wrong("找的那张只算了平常的", D1, runs('self.clock.take(any(r["looked"] for r in rows))', "self.clock.take(False)"), "复算")
        wrong("没了要数十一份", T(yd.HERE, yd.PAIR, 902, "gone_bowl"), runs("if many >= sd.LOST]", "if many > sd.LOST + 1]"), "复算")
        wrong("停的时候张了爪", A, runs("gripper=0.0)", "gripper=-1.0)"), "复算")
        wrong("规则乙读了换以前的状态", A, runs('judged = lambda: raw["state"] if raw_rule else feed.plain', 'judged = lambda: raw["state"]'), "重放")
        wrong("谓词漏进规则乙", A, runs("mid.grip, *feed.fresh), name_emb", 'mid.grip, *feed.fresh) or hasattr(env, "judge") and env.judge.rows[-1][0], name_emb'), "复算")
        wrong("喂真值的其实喂了看到的", fed, runs("        if not self.by_eye:\n            self.plain = state\n            return state\n", "        if not self.by_eye:\n            self.plain = state\n            out = {k: np.array(v) for k, v in state.items()}\n            if self.reports:\n                out[\"obj_pos\"][0] = self.reports[self.k][\"things\"][0][\"pos\"]\n            return out\n"), "收到的")
        add("报完没停", lambda: check(ss.cut(go(A)), A), "齐全")
        add("编号错位", lambda: check(go(T(yd.HERE, yd.PAIR, 902), meta={"file": A["file"]}), A), "齐全")
        add("读错了对照", lambda: check(go(O), O, old=go(T(yd.HERE, yd.TRUTH, 803, yd.OLD))), "老编号")
        add("碗挪了，奶酪也跟着挪了", lambda: check(poke(go(B), lambda r: r["state_obj_pos"].__setitem__((0, 1, 0), 0.5)), B, here=go(T(yd.HERE, yd.TRUTH, 903))), "只动了它")
        # 改记录
        flip = lambda k, i, v: (lambda r: r[k].__setitem__(i, v))
        bump = lambda k, i, v: (lambda r: r[k].__setitem__(i, r[k][i] + v))
        G1, G2 = T(yd.HERE, yd.PAIR, 902, "gone_bowl"), T(yd.HERE, yd.PAIR, 902, "gone_plate")
        for what, t, f, want in (("实发的命令差 1e-6", A, bump("action_cmd", (20, 0), 1e-6), "复算"), ("到手步改了一张", A, flip("eye_a", 9, 11), "复算"), ("碗的状态改了一张", A, lambda r: (r["bowl_why"].__setitem__(9, 4), r["bowl_fresh"].__setitem__(9, False)), "复算"), ("盘子的圈少了一个字节", A, lambda r: r["plate_ring"].__setitem__((3, int(np.flatnonzero(r["plate_ring"][3])[90])), 0), "复算"), ("碗的位置差了 0.002 毫米", A, bump("bowl_pos", (9, 0), 2e-6), "复算"), ("盘子的平移差了 0.002 毫米", A, bump("plate_move", (9, 0), 2e-3), "复算"), ("起点改了一张", A, flip("bowl_start", 9, 2), "复算"), ("去掉几个点改了一张", A, flip("bowl_gone", 9, 77), "复算"), ("送给眼睛的手差一点", A, bump("eye_hand", (9, 0), 1e-4), "齐全"),
                                 ("补没补改了一步", A, flip("hand_held", 9, True), "复算"), ("规则乙看的那一份改了", A, bump("mid_plain", (9, 0, 0), 1e-5), "复算"), ("规则乙记的该不该报改了一步", A, flip("rule_say", 20, True), "复算"), ("场景认的拿起来差一步", A, lambda r: r["meta"].update(lift=r["meta"]["lift"] + 1), "两个拿起来"), ("中间层认的张爪差一步", A, lambda r: r["meta"].update(opened=r["meta"]["opened"] + 1), "两个拿起来"), ("裁判的手掌改了一步", A, flip("judge", (40, 3), True), "接触"), ("老编号的盘子差一个末位", O, lambda r: r["flat"].__setitem__((9, 31), np.nextafter(r["flat"][9, 31], 9)), "老编号"),
                                 ("眼睛的进程里有 MuJoCo", A, lambda r: r["meta"]["last"].update(barred=["mujoco"]), "送过什么"), ("另送了真盘子给眼睛", A, lambda r: r["meta"]["sent"].update({"see depth plate rgb": 1}), "送过什么"), ("编码共用和定下来的不一样", A, lambda r: r["meta"]["eye"].update(share=True), "齐全"), ("提交不对", A, lambda r: r["meta"].update(git_commit="别的"), "齐全"), ("报的时候写的不是对上了", A, lambda r: r["meta"]["event"].update(state=["对上了", "没对上"]), "用眼睛"),
                                 ("碗藏晚了一步", G1, lambda r: r["slide_step"].__setitem__(0, 12), "藏"), ("盘子藏了以后画面里还有", G2, flip("plate_truth", (-1, 0), 1), "藏"), ("镜像的设施摆错了", A, flip("mirror_pos", (0, 0), 9.0), "齐全"), ("滑的向量不是那一局的", R_, lambda r: r["meta"]["slid"]["piece"].__setitem__(0, 0.0), "滑"), ("少滑了一段", R_, lambda r: r.update(slide_step=r["slide_step"][:-1]), "滑"), ("碗挪的方向取了盘子那一行", B, lambda r: r["meta"]["placed"]["tries"][0].update(angle=yd.angles(yd.MOVED, 903)[0]), "摆法"), ("碗挪的方向取了 Y 的表", B, lambda r: r["meta"]["placed"]["tries"][0].update(angle=old.yd.angles(yd.MUG, 803)[0]), "摆法")):
            add(f"改记录：{what}", lambda t=t, f=f: check(poke(go(t), f), t, old=go(t) if t["batch"] == yd.OLD else None, replayed=False), want)
        add("重放抓得住：故意让规则乙读原状态里的（乱码）", lambda: {"重放"} if S.replays(go(A), A, raw_rule=True)[1] else set(), "重放")
        add("只看一样对上就报（盘子正好在要报的时候看不见）", lambda: S.one_is_enough(), "早报了")
        with get_context("fork").Pool(n_jobs) as pool:
            return pool.map(tried, range(len(TODO)), chunksize=1)


# ======================================================================
# 假批次：照登记的清单从头走
# ======================================================================
def whole_batch(run, tables, n_jobs=12):
    """run：入口脚本那个模块。写法照 Y 的。→ [(项, 过没有, 说明)]。"""
    names = ("BASE", "TABLES", "sealed", "golden_same", "weights", "before_run", "redrawn", "replayed", "old_path", "recount")
    keep, out, clean, commit = {k: getattr(run, k) for k in names}, [], run.batch.need_clean, "假" * 40
    with tempfile.TemporaryDirectory() as tmp:
        base, past = Path(tmp) / "pair2", Path(tmp) / "old"
        try:
            run.BASE, run.TABLES, run.sealed, run.golden_same, run.weights, run.before_run, run.batch.need_clean = base, tables, lambda: ([], 3685), lambda: (True, "假的"), lambda: [], lambda *a, **k: [], lambda: None
            run.redrawn, run.old_path = lambda: ("假的重画", True, "假的"), lambda p: str(past / Path(p).name) if str(p).startswith(yt.X_OUT + "/") else p
            run.replayed = lambda arms=(yd.PAIR, yd.IDEAL): run.replay_items([(yd.path(t), t["arm"], *S.both_ways(base, t)) for w in arms for t in run.fifty(w)[::5]] * 5)
            t0 = time.time()
            for b in yd.BATCHES:
                (base / b).mkdir(parents=True)
                (base / b / "plan.json").write_text(json.dumps({"batch": b, "commit": commit, "ckpt_sha256": "假的模型", "ema": "假的", "share": False, "tasks": yd.tasks(b)}))
                (base / b / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 1, "group": "eye", "card before": [], "card most": 0}) + "\n")
            (base / "time/busy.json").write_text(json.dumps({"空": True}))
            for name, said in (("logs/share.json", {"use": False, "items": [["假的", True, ""]], "MB": {"各算的一": [1, 2]}, "一张几毫秒": {"各算的一": [1, 2]}}), ("logs/offline.json", {"passed": True, "items": [["假的", True, ""]]}), ("synth/report.json", {"passed": True, "items": [], "mutants": 0})):
                (base / name).parent.mkdir(exist_ok=True)
                (base / name).write_text(json.dumps(said | {"commit": commit}))
            steps = []
            with Pool(n_jobs) as pool:                              # 开局就挪的真值先跑：滑的向量从它读
                for jobs in (yd.part("offsets")[1], [t for p in yd.PARTS if p != "offsets" for t in yd.part(p)[1]]):
                    steps += pool.map(partial(S.fake_one, base, commit, past), jobs, chunksize=2)
            said = io.StringIO()

            def quiet(f):
                said.seek(0)
                said.truncate()
                with contextlib.redirect_stdout(said):
                    return f()
            lines = lambda: [x for x in said.getvalue().splitlines() if "**不通过**" in x or x.startswith("- ") or "没过" in x]
            for path in base.glob("time/steps/*.npz"):              # 估快慢要读的秒数
                ss.save(path, poke(yt.load(path), lambda r: r["meta"].update(seconds=5.0)))
            ok = True
            for name, f in (("老编号、计时先核", run.gate_old), ("关一：先核，再判六样", run.gate_one)):
                ok = quiet(lambda f=f: f(n_jobs)) and ok
                out.append((f"假批次：{name}，过了", ok, "；".join(lines()[:4]) or "全过"))
            shown = said.getvalue()
            out.append(("假批次：关一只印过没过，不露数", "两样开局都看清" in shown and not any(w in shown for w in ("看清\"", "超过\"", "diff", "停错\"")), ""))
            kept = []
            run.recount = lambda X=None: (kept.clear(), kept.append(keep["recount"](X)))[1] or kept[0]
            ok = quiet(lambda: run.verify(n_jobs)) and ok
            shown = said.getvalue()
            out.append(("假批次：核对印出来的字里没有判据的数，只有宽线用在了几张上", "用到宽线的" in shown and not any(w in shown for w in ("下界", "说对", "放成 ", "超过 10 毫米的各")), ""))
            R = json.loads((base / "report/report.json").read_text())["R"] if (base / "report/report.json").exists() else {}
            out.append((f"假批次：照登记的清单 {len(steps):,} 局、{sum(steps):,} 帧从头走完，核对全过，出了报表", ok, f"{time.time() - t0:.0f} 秒；{R.get('判')}" if ok else "；".join(lines()[:6])))
            if R:
                A, E, N = R["各支"], R["看图五格"], R["另记"]
                kinds = {k for v in A.values() for k, n in v["没说对"].items() if n}
                out.append(("假批次里各种情形都有：没说对的几类；没对上、重找、找到；三个起点里跟着手动的；补过；碰倒；误停；报的那一步往前 12 步不是步步新看清的", kinds >= {"误停", "没放成", "没报", "报早了", "停住以后又不成立了", "手还碰着"} and all(sum(v["状态"].values()) > v["状态"]["对上了"] for v in (E["碗"], E["盘子"])) and E["碗"]["按名字重找"][1] > 0 and E["碗"]["用了哪个起点"]["跟着手动"] > 0 and E["手上的碗"]["拿在手里"]["个"] > 0 and sum(v["碰倒别的"] for v in A.values()) > 0 and R["末帧还在盘子上"]["看图"] > 0 and sum(N["报的那一步往前 12 步，几步是当步新看清两样的"]["看图"].values()) == R["五格合起来"]["看图"]["报了"] > N["报的那一步往前 12 步，几步是当步新看清两样的"]["看图"]["12"] and N["没对上、记空的"] > 0, f"{'、'.join(sorted(kinds))}；碗 {E['碗']['状态']}，起点 {E['碗']['用了哪个起点']}，重找 {E['碗']['按名字重找']}；{N['报的那一步往前 12 步，几步是当步新看清两样的']['看图']}"))
                shutil.move(base / "report", base / "kept")

            def broken(what, do, undo, want, fresh=False):
                """fresh：复算也重新走一遍；不然用上面那一次的，这几样和它无关。"""
                run.recount = keep["recount"] if fresh else lambda X=None: kept[0]
                do()
                try:
                    passed = quiet(lambda: run.verify(n_jobs))
                    hit = [x for x in said.getvalue().splitlines() if "**不通过**" in x]
                    out.append((f"弄坏假批次：{what} → 停，不写报表", not passed and any(want in h for h in hit) and not (base / "report").exists(), "；".join(h.split("|")[1].strip()[:34] for h in hit)))
                finally:
                    undo()
            at = lambda n: base / f"main/steps/{n}.npz"
            a, b, c, d, away = at("moved_ideal_ep933"), at("here_pair_ep945"), at("here_pair_ep946"), at("here_pair_ep950"), base / "away.npz"
            if R:
                broken("少一局", lambda: a.rename(away), lambda: away.rename(a), "齐全")
                broken("两局换了名字", lambda: (b.rename(away), c.rename(b), away.rename(c)), lambda: (b.rename(away), c.rename(b), away.rename(c)), "齐全")

                def tamper():
                    shutil.copy(d, away)
                    ss.save(d, poke(yt.load(d), lambda r: r["judge"].__setitem__((slice(None), 0), True)))
                broken("裁判的谓词改成一直成立，报表和复算都会跟着变，接触、逐步都对", tamper, lambda: shutil.move(away, d), "谓词", fresh=True)
                was = yt.brief

                def flat(rec, x, num=None):
                    r = was(rec, x, num)
                    if yt.eyed(x):
                        r["bowl"]["errs"] = [yt.flat_mm(rec["bowl_pos"][n], rec["bowl_real"][n]) for n in range(1, r["steps"] + 1) if rec["bowl_why"][n] == 0]
                    return r
                broken("报表那边碗的差只算了水平的", lambda: setattr(yt, "brief", flat), lambda: setattr(yt, "brief", was), "重算报表")
                # 关一没过停下的那一条路：看图那五百局那时候还没有跑
                (base / "later").mkdir()
                for q in list((base / "main/steps").glob("*_pair_*.npz")):
                    q.rename(base / "later" / q.name)
                run.recount = keep["recount"]
                g = json.loads((base / "gate_one.json").read_text())
                (base / "gate_one.json").write_text(json.dumps(g | {"passed": False}))
                ok = quiet(lambda: run.stopped(n_jobs))
                page = (base / "report/report.md").read_text() if ok else ""
                out.append(("假批次：关一没过停下的那条路，已经跑了的核完，六样的数和分母写出来，五条写未评", ok and "未评" in page and "没过" in page and "看清" in page, "；".join(lines()[:4])))
        finally:
            run.batch.need_clean = clean
            for k, v in keep.items():
                setattr(run, k, v)
    return out


def main(out=None, run=None):
    """合成检查。给了 out、run（入口脚本）就连假批次一起走，写 report.json；不给就只走前两样，打印。"""
    t0 = time.time()
    with pretend() as tables:
        hand, wrong = by_hand(), faults()
        items = [(f"手算 · {a}", b, c) for a, b, c in hand] + [(f"故意弄错 · {a}", c, b) for a, b, c in wrong] + (whole_batch(run, tables) if run else [])
    passed = all(ok for _, ok, _ in items)
    for a, ok, c in items:
        if run or not ok:
            print("通过  " if ok else "**不通过**", a, f"［{c}］" if c else "")
    print(f"合成检查 {len(items)} 项{'全过' if passed else '没有全过'}：手算 {len(hand)}，故意弄错 {len(wrong)}，假批次 {len(items) - len(hand) - len(wrong)}；{time.time() - t0:.0f} 秒")
    if out is not None:
        run.batch.need_clean()
        run.batch.write_new({Path(out) / "report.json": json.dumps({"passed": passed, "commit": run.batch.head(), "mutants": sum("什么都没弄错" not in a for a, _, _ in wrong), "items": [[a, bool(b), str(c)] for a, b, c in items]}, ensure_ascii=False, indent=1)})
    return passed


# ======================================================================
# 开跑以前离线对一遍：真的记录，不是假的
# ======================================================================
class Replay:
    """放一样东西存下的圈和分数。"""

    def __init__(self, at, rings, scores):
        self.at, self.rings, self.scores = at, rings, scores

    def start(self, box=None):
        pass

    def follow(self, rgb):
        return self.rings[self.at[0]], float(self.scores[self.at[0]])


def again(rec, whole):
    """走真的那份眼睛的代码（pair_look.Eye），圈、分数、按名字找到的框照存下的放 → 和存下的同名的各列。重找的时刻照它自己的钟；那时 Y 没有找过的，就是没找到，不补新圈。"""
    at, words = [0], (yd.BOWL, yd.PLATE)
    rings = [np.unpackbits(rec[f"{w}_ring"], axis=1).reshape(-1, 512, 512).astype(bool) for w in words]

    def find(rgb, names, target):
        every = [[n, float(rec[f"{w}_box_score"][at[0]]), rec[f"{w}_box"][at[0]].tolist()] for n, w in zip(yd.NAMES, words) if rec[f"{w}_found"][at[0]]]
        return look.best(every, target)
    eye = pair_look.Eye([Replay(at, r, rec[f"{w}_score"]) for w, r in zip(words, rings)], find, whole=whole)
    lens, P = place.Lens(rec["cam_pos"], rec["cam_mat"], float(rec["cam_fovy"]), 512), yd.places()
    eye.begin(yd.NAMES, yd.NAMES, lens, np.array(yd.boxes(), float), np.array(P["c"], float))
    cut, rows, clock, a = [np.r_[0, np.cumsum(rec[f"{w}_inside_n"])] for w in words], [[], []], pair.Clock(), []
    for n in range(len(rec["eye_a"])):
        at[0], depth, h = n, np.zeros((512, 512), np.float32), rec["eye_hand"][n]
        for w, r, c in zip(words, rings, cut):
            depth[r[n]] = rec[f"{w}_inside"][c[n]:c[n + 1]]
        got = eye.see(np.zeros((1, 1, 3), np.uint8), depth, (h[:3], pair.matrix(h[3:7]), h[7:9]))[0]
        a.append(clock.take(any(g["looked"] for g in got)))
        for i, g in enumerate(got):
            rows[i].append(g | {"a": a[-1], "inside_n": int(rings[i][n].sum())})
    out = dict(rec) | {"eye_a": np.array(a, np.int32)}
    for w, v in zip(words, rows):
        for keys, kind in ((yr.FLOATS, float), (yr.INTS, np.int32), (yr.BOOLS, bool)):
            out |= {f"{w}_{k}": np.array([g[k] for g in v], kind) for k in keys}
    return out


def offline_one(t):
    """一局，两个开关各走一遍 → {关着的和 Y 存下的哪几栏不同, 另写的脚本逐张核不过的, 开着的数出来的几个数, 开着的另写的脚本逐张核不过的}。"""
    b, c, w, e = t
    rec, other = yt.load(Path(yt.X_OUT) / b / f"steps/{c}_{w}_ep{e:03d}.npz"), script(OTHER)
    T, lift, let = rec["meta"]["event"]["step"], rec["meta"]["lift"], rec["meta"]["let"]
    off, on, r = again(rec, False), again(rec, True), {"path": f"{b}/{c}_{w}_ep{e:03d}"}
    r["不同"] = [k for k in off if k.startswith(("bowl_", "plate_", "eye_")) and not np.array_equal(off[k], rec[k], equal_nan=rec[k].dtype.kind == "f")]
    bad, wide, full = other.eyes_differ(rec, *other.eyes(rec, False))
    r |= {"关着的逐张": bad, "关着的宽线": wide, "关着的走满": {k: len(v) for k, v in full.items()}}
    bad, wide, full = other.eyes_differ(on, *other.eyes(on, True))
    r |= {"开着的逐张": bad, "开着的宽线": wide, "开着的走满": {k: len(v) for k, v in full.items()}}
    for k in (yd.BOWL, yd.PLATE):
        n = np.arange(1, T + 1)
        fit, far = on[f"{k}_why"][n] == 0, 1000 * np.linalg.norm(on[f"{k}_pos"][n] - rec[f"{k}_real"][n], axis=1) > 10
        held = (n > lift) & (n < (let or T + 1)) if lift is not None else np.zeros(T, bool)
        r[k] = [int((fit & far).sum()), int(fit.sum()), yt.longest(fit & far)[0], int((~fit).sum()), int((~fit & held).sum())]
    r["重找变了"] = not np.array_equal(on["bowl_looked"], rec["bowl_looked"]) or not np.array_equal(on["plate_looked"], rec["plate_looked"])
    return r


WANT = {"main": {"bowl": [9, 50362, 3, 1341, 134]}, "check": {"bowl": [0, None, None, 134, None]}}      # 设计第 2 节的表、第 4 节末尾：超过 10 毫米几张，对上了几张，最长连着，没对上，拿在手里没对上；没写的是 None


def offline(base, run, n_jobs=12):
    """开跑以前对一遍 → logs/offline.json。盘子要和 Y 一样：超过几张、对上了几张、没对上几张从 Y 存下的数。"""
    run.batch.need_clean()
    bad, many = run.sealed()
    if bad or (Path(base) / "logs/offline.json").exists():
        raise SystemExit("；".join(bad) or "已经对过了：不覆盖")
    script(OTHER).tables(yd.PLACES.parent)
    jobs = [("main", c, yd.PAIR, e) for c in yd.CELLS for e in range(800, 900)] + [("check", c, yd.FED, e) for c in yd.CELLS for e in range(800, 820)]
    t0 = time.time()
    with get_context("fork").Pool(n_jobs) as pool:
        R = pool.map(offline_one, jobs, chunksize=2)
    was = {"main": [1, 51623, 1, 80, 0], "check": [0, 9791, 0, 49, 0]}      # Y 的盘子，和 Y 的报表一样
    told = lambda key: [[r["path"], r[key]] for r in R if r[key]]
    add = lambda which, k: [(max if j == 2 else sum)(r[k][j] for r in R if r["path"].startswith(which)) for j in range(5)]
    got = {b: {k: add(b, k) for k in (yd.BOWL, yd.PLATE)} for b in ("main", "check")}
    agree = lambda v, want: all(b is None or a == b for a, b in zip(v, want))
    wide = lambda key: f"用到宽线 {sum(len(r[key]) for r in R)} 张 {[[r['path'], *v] for r in R for v in r[key]][:3] or ''}"
    items = [["两个开关都关，走真的那份眼睛的代码：600 局和 Y 存下的逐位相同", not told("不同"), f"{len(R)} 局 {told('不同')[:3] or ''}"], ["两个开关都关，另写的脚本逐张核：和 Y 存下的相同", not told("关着的逐张"), f"{wide('关着的宽线')} {told('关着的逐张')[:3] or ''}"],
             ["打分开着，看图五格的碗：超过 10 毫米 9 张、对上了 50,362、最长连着 3、没对上 1,341、拿在手里 134", agree(got["main"]["bowl"], WANT["main"]["bowl"]), str(got["main"]["bowl"])], ["打分开着，喂真值 100 局的碗：超过 10 毫米 0 张、没对上 134", agree(got["check"]["bowl"], WANT["check"]["bowl"]), str(got["check"]["bowl"])],
             ["打分开着，盘子和 Y 一样", all(got[b]["plate"] == was[b] for b in was), str([got[b]["plate"] for b in was])], ["打分开着，另写的脚本逐张核：和真的那份代码走出来的相同", not told("开着的逐张"), f"{wide('开着的宽线')} {told('开着的逐张')[:3] or ''}"], ["封存的旧记录没有变，用以前、用完以后各核一遍", not run.sealed()[0], f"{many:,} 个文件"]]
    passed = all(ok for _, ok, _ in items)
    print("\n".join(run.table(items)), f"\n离线对一遍{'全过' if passed else '没有全过：停'}；{time.time() - t0:.0f} 秒；重找的时刻变了的 {[r['path'] for r in R if r['重找变了']]}", sep="\n")
    run.batch.write_new({Path(base) / "logs/offline.json": json.dumps({"passed": passed, "commit": run.batch.head(), "items": items, "重找变了": [r["path"] for r in R if r["重找变了"]], "走满": {k: {w: sum(r[k][w] for r in R) for w in (yd.BOWL, yd.PLATE)} for k in ("关着的走满", "开着的走满")}}, ensure_ascii=False, indent=1)})
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
