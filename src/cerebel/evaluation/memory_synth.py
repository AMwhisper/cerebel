"""教一次，留得住 · 第一关：合成检查，不开仿真（设计见 docs/gen2/skill_memory.md 第 4 节）。用真的中间层 Cerebel、移位器和执行器，假的环境和策略。

    python -m cerebel.evaluation.memory_synth          # 14 条逐条报，另加一条：随机世界里"明说脚本 → 独立推算 → 照记忆做"三者对得上

假世界（World）：策略不动手臂；一条原子指令做满 need 步（移位不算），它的谓词就变真。force 可以在给定的步把谓词按住（真或假）。
移位用理想的运动学：末端严格按命令走，每步最多 5 厘米；两条指令的起始区域隔得远，所以换指令时要移位二十来步。
"""
import json
import subprocess
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

import numpy as np

from cerebel.config import Config
from cerebel.control import LIBERO_OSC_ACTIONS, ControlAdapter
from cerebel.evaluation import memory_expect as me
from cerebel.evaluation.memory_design import BOWL, NAMES, ORDER, PHRASE, SAY, SKILL, STOVE
from cerebel.runtime import Cerebel, Repositioner, StallDetector, run_episode
from cerebel.runtime.cards import ANY, MUST, REDO, CardError, CardStore, from_form
from cerebel.runtime.skills import SkillMiddle, run_skill_episode
from cerebel.upper import ScriptedPlanner
from cerebel.upper.phrases import PhraseBook, PhrasePlanner

FAR = {BOWL: 0.0, STOVE: 1.0}                                       # 两条指令起始区域的 x（米）
Run = namedtuple("Run", "out mid world planner calls gen")
MAX = 60                                                            # 假世界里每句最多几步


class FakePolicy:
    """动作全 0；记下采样了几次，并照真的扩散策略那样每次从随机流里取数。"""

    def __init__(self, n):
        self.n, self.calls = n, 0

    def predict_action(self, obs, generator=None):
        import torch
        self.calls += 1
        a = torch.randn((1, self.n, 7), generator=generator)
        a[..., :] = a * 0
        return {"action": a}


class World:
    def __init__(self, need=None, force=(), start=(False, False)):
        self.need, self.force = {BOWL: 12, STOVE: 12, **(need or {})}, list(force)
        self.true, self.worked, self.t, self.x, self.cmds, self.hist = dict(zip((BOWL, STOVE), start)), {BOWL: 0, STOVE: 0}, 0, 0.0, [], []

    def state(self):
        return {"obj_pos": np.zeros((4, 3)), "obj_quat": np.tile([0, 0, 0, 1.0], (4, 1)), "site_pos": np.zeros((7, 3)), "fixture_qpos": np.zeros(4),
                "eef_pos": np.array([self.x, 0, 1.0]), "eef_quat": np.array([0, 0, 0, 1.0]), "gripper_qpos": np.zeros(2)}

    def check(self, text):
        for a, b, k, v in self.force:
            if k == text and a <= self.t <= b:
                return v
        return self.true[text]

    def step(self, cmd, doing, moving):
        self.t += 1
        self.cmds.append(np.array(cmd, dtype=np.float64))
        self.x += float(cmd[0]) * 0.05
        if not moving:
            self.worked[doing] += 1
            if self.need[doing] is not None and self.worked[doing] >= self.need[doing]:
                self.true[doing] = True
        self.hist.append((self.check(BOWL), self.check(STOVE), moving))
        return self.state()


def middle(world, repo=True, max_steps=MAX):
    import torch
    cfg = Config()
    regions = {t: {"pos_mean": [x, 0, 1.0], "rms_radius": 0.001, "quat_mean_xyzw": [0, 0, 0, 1.0]} for t, x in FAR.items()}
    pol = FakePolicy(cfg.n_action_steps)
    return Cerebel(pol, cfg, lambda t: torch.zeros(512), world.check, stall=StallDetector(window=25, dist=0.01), max_instr_steps=max_steps,
                   start_regions=regions if repo else None, repositioner=Repositioner() if repo else None, done_hold=10)


def _go(loop, mid, inner, planner, world, task, seed=0):
    env_step = lambda cmd: world.step(cmd, inner.instruction, inner.repositioning)
    out = loop(planner, mid, task, world.state(), seed, env_step, adapter=ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS), max_total_steps=900)
    return Run(out, mid, world, planner, inner.policy.calls, inner.gen.get_state().numpy().tobytes())


def say(root, plan, world=None, hand=None, repo=True, upper="upper.json"):
    """照记忆做一回合：root 下的 upper.json 和 cards/。plan：[("say", 口令) 或 ("atom", 指令)]。"""
    world = world or World()
    inner = middle(world, repo)
    mid = SkillMiddle(inner, world.check, CardStore(Path(root) / "cards"), ORDER["A"], hand_clear=None if hand is None else lambda s: hand)
    planner = PhrasePlanner(PhraseBook(Path(root) / upper), {"t": plan}, accept=lambda: world.check(BOWL) and world.check(STOVE))
    return _go(run_skill_episode, mid, inner, planner, world, "t")


def script(order, world=None, repo=True, wrap=False, root=None, planner=None):
    """只发原子指令：wrap 时包上执行器、走兼容循环，否则是原来的中间层和 run_episode。"""
    world = world or World()
    inner = middle(world, repo)
    planner = planner or ScriptedPlanner({"t": list(order)})
    if not wrap:
        return _go(run_episode, inner, inner, planner, world, "t")
    return _go(run_skill_episode, SkillMiddle(inner, world.check, CardStore(root), ORDER["A"]), inner, planner, world, "t")


def teach(root, who, **kw):
    """教一套记忆：口令文件（两套一样）和 rule-1 的卡片。"""
    root = Path(root)
    book = PhraseBook(root / "upper.json")
    book.teach(PHRASE, SKILL)
    book.save()
    CardStore(root / "cards").save(from_form(SKILL, [(t, SAY[t]) for t in ORDER[who]], **{"order": MUST, "if_done": "skip", **kw}))
    return root


SPEAK = [("say", PHRASE)]
sent = lambda r: [t for _, t, _ in r.mid.issued]
last = lambda r: r.out["events"][-1] if r.out["events"] else {"kind": None, "info": {"why": None}}
why = lambda r: (last(r)["kind"], (last(r)["info"] or {}).get("why"))
after = lambda r: r.out["steps"] - next(e["step"] for e in r.planner.trace if e["what"] == "say")      # 口令之后走了几步


def items(tmp):
    """→ [(第几条, 名称, 过不过, 看到了什么)]。tmp：可以随便写的空目录。"""
    tmp, out = Path(tmp), []
    new = lambda name, who="A", **kw: teach(tmp / name, who, **kw)
    add = lambda n, name, checks: out.append((n, name, all(ok for ok, _ in checks), "；".join(f"{'' if ok else '✗ '}{s}" for ok, s in checks)))
    A, B = new("a"), new("b", "B")

    # 1 没教过
    c = []
    r = say(A, [("say", "没教过")])
    c.append((r.out["finish"] == "unknown_phrase" and not r.world.cmds, f"上层不认识口令：{r.out['finish']}，{len(r.world.cmds)} 个动作"))
    def refuse(root, want, label):
        r = say(root, SPEAK)
        c.append((why(r) == ("refused", want) and not r.world.cmds and not r.mid.issued and r.out["steps"] == 0, f"{label}：{why(r)[1]}，{len(r.world.cmds)} 个动作"))
    x = new("no_card")
    CardStore(x / "cards").delete(SKILL)
    refuse(x, "unknown_skill", "中层不认识技能名")
    x = new("version")
    b = PhraseBook(x / "upper.json")
    b.teach(PHRASE, f"{SKILL}@2")
    b.save()
    refuse(x, "version_mismatch", "卡片版本对不上")
    x = new("missing")
    CardStore(x / "cards").save(from_form(SKILL, [(BOWL, SAY[BOWL]), ("open the window", "开窗")], order=MUST))
    refuse(x, "missing_skill", "缺了要用的技能")
    add(1, "没教过：不认识，0 个动作", c)

    # 2 甲、乙
    add(2, "甲、乙：下令顺序相反", [(tuple(sent(r)) == ORDER[w] and why(r) == ("done", "complete") and r.out["finish"] == "plan_complete", f"{NAMES[w]}：{' → '.join(SAY[t] for t in sent(r))}，{why(r)[0]}")
                                      for w, r in (("A", say(A, SPEAK)), ("B", say(B, SPEAK)))])

    # 3 新开一个进程读回来
    code = ("import sys, json; from cerebel.runtime.cards import CardStore; from cerebel.upper.phrases import PhraseBook; from dataclasses import asdict; r = sys.argv[1]; "
            "n = PhraseBook(r + '/upper.json').lookup(sys.argv[2]); s = CardStore(r + '/cards'); print(json.dumps([n, s.say(n), asdict(s.resolve(n))], ensure_ascii=False))")
    c = []
    for w, root in (("A", A), ("B", B)):
        from dataclasses import asdict
        got = json.loads(subprocess.run([sys.executable, "-c", code, str(root), PHRASE], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
        s = CardStore(root / "cards")
        c.append((got == json.loads(json.dumps([SKILL, s.say(SKILL), asdict(s.resolve(SKILL))])), f"{NAMES[w]}：另一个进程读到的口令、念出来的话、要做的事相同"))
    add(3, "存盘、退出，新开一个进程读回来：和退出前相同", c)

    # 4 只对调卡片
    x, y = new("sa"), new("sb", "B")
    pa, pb = CardStore(x / "cards").path(SKILL), CardStore(y / "cards").path(SKILL)
    ups, (ca, cb) = [(p / "upper.json").read_bytes() for p in (x, y)], (pa.read_bytes(), pb.read_bytes())
    pa.write_bytes(cb), pb.write_bytes(ca)
    ra, rb = say(x, SPEAK), say(y, SPEAK)
    add(4, "只对调中层卡片：顺序跟着对调", [(ups[0] == ups[1] == (x / "upper.json").read_bytes(), "上层文件一样，没动"), (tuple(sent(ra)) == ORDER["B"], "甲的口令 + 乙的卡片 → 乙的顺序"),
                                                   (tuple(sent(rb)) == ORDER["A"], "乙的口令 + 甲的卡片 → 甲的顺序")])

    # 5 删掉卡片
    x = new("del")
    r1 = say(x, SPEAK)
    CardStore(x / "cards").delete(SKILL)
    r2 = say(x, SPEAK)
    add(5, "删掉卡片：又不认识", [(why(r1)[0] == "done" and why(r2) == ("refused", "unknown_skill") and not r2.world.cmds, f"删之前 {why(r1)[0]}，删之后 {why(r2)[1]}、{len(r2.world.cmds)} 个动作")])

    # 6 四种开头 × 甲乙
    c = []
    for w, root in (("A", A), ("B", B)):
        p, q = ORDER[w]
        for label, before in (("都没做", []), ("只做好第一件", [p]), ("只做好第二件", [q]), ("都做好", [p, q])):
            r = say(root, [("atom", t) for t in before] + SPEAK)
            want = [t for t in (p, q) if t not in before]
            ok = sent(r) == before + want and why(r) == ("done", "complete") and last(r)["info"]["skipped"] == [t for t in (p, q) if t in before] and (after(r) == 0) == (not want)
            c.append((ok, f"{NAMES[w]}·{label}：口令后做 {len(want)} 件、走 {after(r)} 步"))
    add(6, "四种开头 × 甲乙", c)

    # 7 两种做法
    r = say(A, SPEAK, World(start=(True, False)))
    c = [(sent(r) == [BOWL, STOVE] and last(r)["info"]["skipped"] == [], "使它成立，只有此刻为真、没报过完成：照做")]
    x = new("redo")
    CardStore(x / "cards").save(from_form(SKILL, [(BOWL, SAY[BOWL], REDO), (STOVE, SAY[STOVE])], order=MUST))
    r = say(x, [("atom", BOWL)] + SPEAK, World(force=[(30, 34, BOWL, False)]))
    n = next(s for s, t, _ in r.mid.issued[1:] if t == BOWL)
    c.append((sent(r) == [BOWL, BOWL, STOVE] and why(r)[0] == "done" and r.mid.issued[2][0] == 34 + 10, f"这次要做一遍，已成立也照做：第 {n} 步重下，第 30～34 步谓词假过，第 {r.mid.issued[2][0]} 步才算做完"))
    r = say(x, SPEAK, World(start=(True, False)))
    c.append((why(r) == ("handback", "timeout") and last(r)["info"]["which"] == [BOWL] and r.out["steps"] == MAX, "这次要做一遍，谓词原来就为真、一直没假过：不算完成，到超时"))
    r = say(x, SPEAK)
    c.append((why(r)[0] == "done", "这次要做一遍，原来是假的：做成就算"))
    add(7, "“使它成立”和“这次要做一遍”", c)

    # 8 第一件超时：三种顺序 × 手离没离开
    c = []
    for order, zh in ((MUST, "必须"), (ANY, "都行"), (None, "未知")):
        x = new(f"late_{zh}", order=order)
        for hand in (True, False):
            r = say(x, SPEAK, World(need={BOWL: None}), hand=hand)
            if order == ANY and hand:                               # 改做另一件；做完后再下达超时的那件，又超时，没有可换的了
                ok = sent(r) == [BOWL, STOVE, BOWL] and why(r) == ("handback", "timeout") and last(r)["info"]["finished"] == [STOVE]
                text = "改做另一件，做成了；原来那件再下达一次仍超时，停下交还"
            elif order is None:
                ok, text = sent(r) == [BOWL] and why(r) == ("ask", "order") and r.out["steps"] == MAX, "只问，不擅自换"
            else:
                ok, text = sent(r) == [BOWL] and why(r) == ("handback", "timeout") and r.out["steps"] == MAX, "停下，交还"
            c.append((ok, f"{zh}·手{'空了并离开' if hand else '没离开'}：{text}"))
    x = tmp / "late_都行"
    r = say(x, SPEAK, World(need={BOWL: None}))
    c.append((why(r) == ("handback", "timeout") and last(r)["info"]["hand"] == "未知", "另加·都行·没人判断手：记未知，停下交还"))
    r = say(x, SPEAK, World(need={BOWL: 90}), hand=True)
    c.append((sent(r) == [BOWL, STOVE, BOWL] and why(r)[0] == "done", "另加·都行·空了并离开：换过去再回来，两件都做成"))
    add(8, "第一件超时：必须、都行、未知 × 手空离开了、没离开", c)

    # 9 问到答案后写回
    x = tmp / "late_未知"
    s = CardStore(x / "cards")
    v0 = s.get(SKILL)[0]
    s.answer(SKILL, MUST)
    v1 = s.get(SKILL)[0]
    r = say(x, SPEAK, World(need={BOWL: None}), hand=True)
    add(9, "问到答案后写回", [(v0["version"] == 1 and v1["version"] == 2 and v1["order"] == {"value": MUST, "source": "老师说的"}, f"版本 {v0['version']} → {v1['version']}，来源“{v1['order']['source']}”"),
                              ({k: v for k, v in v0.items() if k not in ("order", "version")} == {k: v for k, v in v1.items() if k not in ("order", "version")}, "别的项没动"),
                              (why(r) == ("handback", "timeout"), "再碰到：按答案停下，不再问")])

    # 10 移位途中丢了
    r0 = say(A, SPEAK)
    t1 = r0.mid.issued[1][0]                                        # 第一件报完成、开始移位的步
    n_move = sum(m for *_, m in r0.world.hist)
    r = say(A, SPEAK, World(force=[(t1 + 3, 999, BOWL, False)]))
    c = [(why(r) == ("handback", "lost") and last(r)["info"]["which"] == [BOWL] and r.out["steps"] == t1 + 12 and n_move > 12 and all(m for *_, m in r.world.hist[t1:]) and r.world.worked[STOVE] == 0,
          f"第 {t1} 步开始移位（全程 {n_move} 步），第 {t1 + 3} 步起不成立：第 {r.out['steps']} 步停下，第二件一步没做")]
    r = say(B, [("atom", STOVE)] + SPEAK, World(force=[(t1 + 1, 999, STOVE, False)]))
    c.append((why(r) == ("handback", "lost") and last(r)["info"]["which"] == [STOVE] and last(r)["info"]["skipped"] == [STOVE] and r.out["steps"] == t1 + 10, f"收到口令前就做好的，途中丢了：第 {r.out['steps']} 步停下"))
    r = say(A, SPEAK, World(force=[(t1 + 3, t1 + 11, BOWL, False)]))
    c.append((why(r)[0] == "done", "只假了 9 步又回来：不算丢"))
    add(10, "移位途中丢了第一件：停下，不做第二件", c)

    # 11 同一步碰到两件事
    end = r0.out["steps"]                                           # 不出事时第二件报完成的步
    r = say(A, SPEAK, World(force=[(end - 9, 999, BOWL, False)]))
    c = [(why(r) == ("handback", "lost") and r.out["steps"] == end and last(r)["info"]["together"] == "done", f"第 10 步丢了和报完成（第 {end} 步）：算丢了")]
    late = r0.mid.issued[1][0] + n_move + MAX                       # 第二件超时的步
    r = say(A, SPEAK, World(need={STOVE: None}, force=[(late - 9, 999, BOWL, False)]))
    c.append((why(r) == ("handback", "lost") and r.out["steps"] == late and last(r)["info"]["together"] == "timeout", f"第 10 步丢了和超时（第 {late} 步）：算丢了"))
    r = say(A, SPEAK, World(need={BOWL: MAX - 9}))
    c.append((sent(r) == [BOWL, STOVE] and r.mid.issued[1][0] == MAX and why(r)[0] == "done", f"报完成和超时（第 {MAX} 步）：算完成"))
    r = say(A, SPEAK, World(force=[(end - 2, 999, BOWL, False)]))
    c.append((why(r) == ("handback", "not_true") and last(r)["info"]["which"] == [BOWL] and r.out["steps"] == end and r.out["finish"] == "handback:not_true", "最后一步第一件刚好不成立、不到 10 步：不报完成，说明哪件"))
    add(11, "同一步碰到两件事", c)

    # 12 只发原子指令
    c = []
    retry = lambda: ScriptedPlanner({"t": [BOWL, STOVE]}, on_stall="retry")
    reissue = lambda: ScriptedPlanner({"t": [STOVE, BOWL]}, on_timeout="reissue")
    insert = lambda w: ScriptedPlanner({"t": [(BOWL, None), (STOVE, "bowl")]}, check=lambda p: w.check(BOWL), restore=[("bowl", BOWL)])
    for label, mk, pl in (("甲的顺序", lambda: World(), None), ("乙的顺序", lambda: World(), lambda w: ScriptedPlanner({"t": list(ORDER["B"])})), ("第二件超时", lambda: World(need={STOVE: None}), None),
                          ("停滞后重下", lambda: World(need={BOWL: 40, STOVE: None}), lambda w: retry()), ("超时后重下", lambda: World(need={STOVE: 90}), lambda w: reissue()),
                          ("插入再回来", lambda: World(force=[(55, 62, BOWL, False)], need={STOVE: 30}), insert)):
        w1, w2 = mk(), mk()
        r1, r2 = (script(ORDER["A"], w, planner=pl(w) if pl else None, wrap=k, root=tmp / "a/cards") for k, w in ((False, w1), (True, w2)))
        same = r1.out == r2.out and np.array_equal(w1.cmds, w2.cmds) and w1.hist == w2.hist and (r1.calls, r1.gen) == (r2.calls, r2.gen) and r1.planner.trace == r2.planner.trace
        kinds = {x["mode"] for x in r1.out["commands"]}
        c.append((same and (label != "插入再回来" or "resume" in kinds) and (label != "停滞后重下" or "retry" in kinds), f"{label}：{r1.out['steps']} 步，命令、事件、采样次数、随机流相同"))
    add(12, "只发原子指令：与不包执行器逐步相同", c)

    # 13 引用
    x = new("nest")
    s = CardStore(x / "cards")
    s.save(from_form("rule-2", [("@" + SKILL, "照 rule-1 做")], order=MUST))
    b = PhraseBook(x / "upper.json")
    b.teach(PHRASE, "rule-2")
    b.save()
    r1 = say(x, SPEAK)
    s.mark_tried("rule-2", "合成检查做过一次")
    t1_ = s.tried("rule-2")
    s.path(SKILL).write_bytes(cb)
    r2, t2 = say(x, SPEAK), s.tried("rule-2")
    c = [(tuple(sent(r1)) == ORDER["A"] and tuple(sent(r2)) == ORDER["B"] and why(r2)[0] == "done", "外层引用 rule-1；rule-1 从甲换成乙，外层跟着变"),
         (t1_ is not None and t2 is None and "还没试" in s.say("rule-2"), "外层的“试过的范围”作废")]
    for label, cards in (("自己引用自己", {"rule-2": "@rule-2"}), ("两张互相引用", {"rule-2": "@rule-3", "rule-3": "@rule-2"})):
        for n_, use in cards.items():
            s.save(from_form(n_, [(use, "转")], order=MUST))
        r = say(x, SPEAK)
        c.append((why(r) == ("refused", "cycle") and not r.world.cmds, f"{label}：拒绝，{len(r.world.cmds)} 个动作"))
    add(13, "引用", c)

    # 14 故意弄坏
    x = new("broken")
    p = CardStore(x / "cards").path(SKILL)
    good = json.loads(p.read_text())
    n_bad, slipped = 0, []
    def broken(label, change):
        nonlocal n_bad
        card = json.loads(json.dumps(good))
        change(card)
        p.write_text(json.dumps(card, ensure_ascii=False))
        r = say(x, SPEAK)
        n_bad += 1
        if why(r) != ("refused", "bad_card") or r.world.cmds or r.mid.issued:
            slipped.append(label)
    for k in good:
        broken(f"缺 {k}", lambda d: d.pop(k))
    for k in ("order", "if_done", "on_lost", "on_timeout", "hand", "tried"):
        for f in good[k]:
            broken(f"{k} 缺 {f}", lambda d: d[k].pop(f))
        broken(f"{k} 来源写错", lambda d: d[k].update(source="听说的"))
    for f in good["steps"][0]:
        broken(f"第 1 件缺 {f}", lambda d: d["steps"][0].pop(f))
    broken("第 2 件来源写成通用规则", lambda d: d["steps"][1].update(source="通用规则"))
    broken("顺序写了必须，来源却是未知", lambda d: d["order"].update(source="未知"))
    broken("手里有没有东西写了有，来源是老师", lambda d: d["hand"].update(value="空", source="老师说的"))
    broken("多一项", lambda d: d.update(note="x"))
    broken("名字与文件名不同", lambda d: d.update(name="rule-9"))
    p.write_text("{")
    c = [(not slipped, f"{n_bad} 种缺项和写错的来源，执行前全部报错，0 个动作" + (f"；漏掉 {slipped}" if slipped else "")), (why(say(x, SPEAK)) == ("refused", "bad_card"), "文件只写了一半：报错")]
    try:
        CardStore(x / "cards").save({**good, "order": {"value": MUST, "source": "未知"}})
        c.append((False, "存盘时没有核"))
    except CardError:
        c.append((True, "存盘时也核"))
    add(14, "故意弄坏", c)

    # 另加：随机世界里三者对得上
    n, bad, kinds = 0, [], {}
    for i in range(300):
        rng = np.random.default_rng([20261226, i])
        for w, root in (("A", A), ("B", B)):
            need = {t: None if rng.random() < 0.1 else int(rng.integers(1, 55)) for t in ORDER["A"]}
            force = []
            for _ in range(rng.integers(0, 4)):
                a = int(rng.integers(5, 140))
                force.append((a, a + int(rng.choice([2, 8, 9, 10, 30, 900])), ORDER["A"][int(rng.integers(2))], bool(rng.random() < 0.15)))
            mk = lambda: World(need, force)
            s_ = script(ORDER[w], mk())
            H = s_.world.hist
            pred = {BOWL: np.array([h[0] for h in H]), STOVE: np.array([h[1] for h in H])}
            sent_ = [[c_["step"], c_["instruction"]] for c_ in s_.out["commands"] if c_["kind"] == "instruct"]
            e = me.derive(ORDER[w], pred, sent_, np.array([h[2] for h in H]), max_steps=MAX)
            r = say(root, SPEAK, mk())                               # 从头说口令
            k = e["stop"]
            got = (r.out["steps"], *why(r), last(r)["info"].get("which", []), [x_[:2] for x_ in r.mid.issued], r.world.hist, [c_.tobytes() for c_ in r.world.cmds])
            want = (k, "done" if e["why"] == "done" else "handback", "complete" if e["why"] == "done" else e["why"], e["which"], e["issued"], H[:k], [c_.tobytes() for c_ in s_.world.cmds[:k]])
            other = say(B if w == "A" else A, [("atom", ORDER[w][0])] + SPEAK, mk())      # 先用原子指令做第一件，再对另一套说口令
            f = me.with_first_done(e)
            pre_ok = (other.out["steps"], other.world.hist, [x_[:2] for x_ in other.mid.issued]) == (k, H[:k], e["issued"])
            pre_ok &= (last(other)["info"]["skipped"], why(other)[1]) == (f["skipped"], want[2]) if f["said"] else other.out["finish"] == "timeout"
            n += 2
            kinds[e["why"]] = kinds.get(e["why"], 0) + 1
            bad += [(i, w, e, got[:5])] if got != want or not pre_ok else []
    add("另加", "随机世界：明说脚本 → 独立推算 → 照记忆做", [(not bad and set(kinds) == {"done", "not_true", "lost", "timeout"}, f"{n} 回合，停点、理由、下达、谓词、命令不同 {len(bad)}；推算的停因 {kinds}" + (f"；{bad[:2]}" if bad else ""))])
    return out


def main():
    with tempfile.TemporaryDirectory() as d:
        res = items(d)
    for n, name, ok, text in res:
        print(f"{'通过' if ok else '不过'}  {n}  {name}：{text}")
    if not all(ok for *_, ok, _ in res):
        raise SystemExit("合成检查没有全过")
    return res


if __name__ == "__main__":
    main()
