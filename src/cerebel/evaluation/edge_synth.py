"""「拿起、停住」流程里两处边角的合成检查（任务见 docs/gen2/retreat.md"修两处边角"一节），不开仿真。

    python -m cerebel.evaluation.edge_synth
  锁住    没退开（not_clear）交还以后，这一轮再来什么都停在原地、再交还一次；只有 reset 解开
  停满了  旧任务的 ready 带着 then 时（停的时候排了一句），不算新计划的进度
检查都写成"→ 问题列表"的函数，先用在现在的代码上，再用在改之前的代码上（从 git 取 BEFORE 那一份）：前者应当没有问题，后者每种都应当查得出。
"""
import tempfile
from pathlib import Path

import numpy as np

from cerebel.control import ControlAdapter
from cerebel.evaluation import adopt_synth as ad
from cerebel.evaluation import pickwait as pw
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation import retreat_synth as rs
from cerebel.evaluation.adopt_synth import BASIC, PLATE, TOP, Drive, S, X
from cerebel.evaluation.redirect_design import TEXT
from cerebel.protocols import CONTINUE, Command
from cerebel.runtime.cards import CardStore, slot_form
from cerebel.runtime.skills import run_skill_episode

BEFORE = "c9cf70c"                                                  # 改之前的最后一个提交
WITH, WITHOUT = pd.SKILL, "rule-3"                                  # 放完还有一件（打开炉子）的卡片；只有拿、问、放三项的卡片
ANSWER, STOPPED = 340, X.steps + S                                  # 第二轮在哪一步答；没退开时停下的那一步
LOW_LID = (S, lambda t: 0.03 if t <= STOPPED else 1.0)              # 抬的 20 步里只升得了 3 厘米；之后天花板撤掉，手不动只能是因为没让它动
WAYS = (("明说", {}), ("照卡片", {0: WITH, 100: "柜顶"}))
CASES = (("重说原句", pd.STOVE), ("换说拿起碗", pd.PICK), ("换说放盘子", PLATE), ("换说放炉子", TEXT[1]), ("说技能名", WITH), ("说另一个技能名", WITHOUT), ("说不认识的名字", "冰箱"))


def teach(root):
    """两张卡片。第二张的载体故意不同，好看出载体改没改。"""
    mem = base.teach(root)
    CardStore(mem[1]).save(slot_form(WITHOUT, (pd.PICK, "拿起碗"), (pd.QUESTION, pd.OPTIONS), "放到你说的地方", [], (PLATE, "放到盘子")))
    return mem


def fresh(seed):
    import torch
    return pw.digest(torch.Generator().manual_seed(seed).get_state().numpy())


# ======================================================================
# 锁住
# ======================================================================
def lock_faults(x, says, queued=None, who=(pd.STOVE,)):
    """没退开以后，在 says = [(步, 说什么)] 各说一句 → 问题列表。queued：抬的途中排了队、没做的那句；who：每次交还报的名字，照卡片时另有放在哪、做完了哪几件、第几版。"""
    bad, ok = [], lambda cond, what: None if cond else bad.append(what)
    back, inner = [e for e in x.events if e.kind == "handback"], x.inner
    ok([e.step for e in back] == [STOPPED, *(t for t, _ in says)] and len([e for e in x.events if e.step >= STOPPED]) == len(back), f"第 {STOPPED} 步之后报的事 {[(e.step, e.kind) for e in x.events if e.step >= STOPPED]}")
    ok(all(e.info["why"] == "not_clear" and abs(e.info["rise"] - 0.03) < 1e-9 for e in back), "理由或净升高")
    ok([e.info.get("dropped") for e in back] == [queued, *(w for _, w in says)], "没做的是哪一句")
    ok(all((e.instruction, *(e.info[k] for k in ("place", "finished", "version") if k in e.info)) == who for e in back), "交还的名字、放在哪、做完了哪几件")
    ok(x.first_move is None and (x.col("hold")[S:] == -1).all() and (x.cmds[S:, -1] == -1).all() and not x.col("sampled")[S:].any() and not any(c >= S for c in x.calls), "停着，爪张着，不移位，不采样")
    ok(np.abs(np.array(x.p[STOPPED:]) - x.p[STOPPED]).max() < 1e-9 and np.abs(x.cmds[STOPPED:, :6]).max() < 1e-9, "手不动")
    ok(len(inner.lifts) == 1 and x.lifted == ad.span() and inner.n == 2 and len(inner.start_checks) == 1, "没有再抬、没有换阶段、没有再查起始区域")
    ok(pw.digest(inner.gen.get_state().numpy()) == fresh(2_000_007), "没有取随机数，也没有重设")
    return bad


def locks(code, mem):
    """每种情形跑一遍 → {名称: 问题列表}。跑到一半报错也算问题（改之前的代码会拿着技能名、不认识的名字去做）。"""
    out = {}
    for way, first in WAYS:
        slot, start = (mem, {**first}) if first else (None, BASIC)
        def run(says, queued=None, more=lambda x: [], who=(WITH, "柜顶", [TOP], 1) if first else (pd.STOVE,), said=None, slot=slot, start=start):
            said = said or queued                                   # 抬的途中说的；排队的那句（queued）可能是它展开以后的
            try:
                x = Drive({**start, **({S + 7: said} if said else {}), **dict(says)}, lid=LOW_LID, slot=slot, code=code, until=300)
            except (KeyError, ValueError) as e:
                return [f"报错 {type(e).__name__}"]
            return lock_faults(x, says, queued, who) + more(x)
        kept = lambda x: [] if not first or x.mid.plan is None and x.inner.carrier == TEXT[1] and [w for _, w in x.mid.issued] == [pd.PICK, TOP, pd.STOVE] else ["计划、载体或下达的记录被改了"]
        for name, word in CASES:
            out[f"{way}：{name}"] = run([(STOPPED + 5, word)], more=kept)
        out[f"{way}：交还的那一步当场说"] = run([(STOPPED, PLATE)], more=kept)
        out[f"{way}：连说三次"] = run([(STOPPED + 5, pd.STOVE), (STOPPED + 6, pd.PICK), (STOPPED + 40, PLATE)], more=lambda x: kept(x) + ([] if x.inner.hold is not None and np.array_equal(x.inner.hold[0], x.p[STOPPED]) else ["停住的目标变了"]))
        out[f"{way}：抬的途中排了放盘子，之后再说拿起碗"] = run([(STOPPED + 5, pd.PICK)], PLATE, who=(pd.STOVE,))
        if first:                                                   # 抬的途中换了卡片：交还的是新的那张，它的"拿起碗"没有做；说不认识的名字，当场就说不认识，没有排队
            # 2026-12-26 改过：不认识的那条原来断言"交还的只是打开炉子那句"，因为当时说一句不认识的会把计划丢掉。现在拒绝不动手上的计划（docs/gen2/pause.md 第 12 节），所以照旧带着原来那张卡片
            out[f"{way}：抬的途中排了另一个技能名，之后再说原来的"] = run([(STOPPED + 5, WITH)], pd.PICK, who=(WITHOUT, None, [], 1), said=WITHOUT)
            out[f"{way}：抬的途中说了不认识的名字，之后再说一遍"] = run([(STOPPED + 5, "冰箱")], said="冰箱")
    x = Drive({**BASIC, STOPPED + 5: "冰箱", STOPPED + 6: WITH}, lid=LOW_LID, slot=mem, code=code, until=300)
    out["照卡片的执行器，直接说原子指令时锁住：不认识的名字、技能名"] = lock_faults(x, [(STOPPED + 5, "冰箱"), (STOPPED + 6, WITH)]) + ([] if x.mid.plan is None and x.mid.name is None else ["查了卡片"])
    return out


def reset_faults(code, mem):
    """锁住以后 reset：下一轮和全新的一份从头到尾一样。"""
    bad = []
    for way, first in WAYS:
        start, slot = first or BASIC, mem if first else None
        x = Drive({**start, STOPPED + 5: PLATE}, lid=LOW_LID, slot=slot, code=code, until=230)
        locked, x.world.lid = x.inner.locked, None
        x.go(start, 300)
        y = Drive(start, slot=slot, code=code, until=300)
        bad += [] if locked and not x.inner.locked and np.array_equal(x.cmds, y.cmds) and x.events == y.events and x.first_move == STOPPED + 1 else [way]
    return bad


def alike(a, b):
    """两份代码跑同一串话，逐步相同。"""
    log = lambda x: (x.mid.log, x.mid.issued) if x.mid is not x.inner else None
    return np.array_equal(a.cmds, b.cmds) and a.calls == b.calls and a.now == b.now and [vars(e) for e in a.events] == [vars(e) for e in b.events] and a.inner.marks == b.inner.marks and a.inner.samples == b.inner.samples and a.inner.start_checks == b.inner.start_checks and log(a) == log(b)


class Stubborn:
    """不肯停的上层：交还以后过 5 步又说一句，一共说三次才结束。each：同一步里立刻重说。"""

    def __init__(self, each=False):
        self.each = each

    def start(self, task):
        self.said, self.at = 0, None
        return Command("instruct", pd.PICK)

    def on_event(self, ev):
        if ev.kind == "handback":
            self.at = ev.step + 5
            return Command("instruct", pd.STOVE) if self.each else Command("finish", reason="gave_up") if self.said == 3 else CONTINUE
        return Command("instruct", pd.STOVE) if ev.kind == "ready" else CONTINUE

    def on_tick(self, step):
        if step == 100:
            return Command("instruct", TOP)
        if self.at == step:
            self.said += 1
            return Command("instruct", PLATE)
        return CONTINUE


def loop(planner):
    """经过真的运行循环。"""
    x = Drive({}, lid=LOW_LID, until=0)
    adapter = ControlAdapter(x.kit.action_spec, x.world.control_spec)

    def step(cmd):
        x.inner.sent(cmd)
        return x.world.step(cmd)
    return run_skill_episode(planner, x.inner, "说", x.world.reset(), 7, step, adapter=adapter, tick_every=1, max_total_steps=400)


# ======================================================================
# 停满了
# ======================================================================
def two_rounds():
    """第一轮放柜顶（第 129 步放好，第 189 步停满），碗随后回到桌上；第 300 步起又拿得起来，第 380 步起在盘子上。炉子的谓词一直是真的：谁去开炉子，十步就报做完。"""
    return base.Script(up=lambda t: 0.05 if 20 <= t < 125 or t >= 300 else 0.0, preds={5: base.late(120), 9: base.late(380), 8: base.late(0)})


def second(old, new, at, lift_off, mem, code=pw):
    return Drive({0: old, 100: "柜顶", at: new, ANSWER: "盘子"}, sc=two_rounds(), slot=mem, lift_off=lift_off, code=code, until=560)


def ready_faults(x, old, new, at):
    """第一轮用 old 这张卡片，第 at 步之后说 new → 第二轮的问题列表：真的先拿起，再问，没答不动，答了才放，报做完时每件都做过。"""
    bad, ok = [], lambda cond, what: None if cond else bad.append(what)
    items = [PLATE, *([pd.STOVE] if new == WITH else [])]
    late = [x.now[t]["instr"] for t in range(S, len(x.now)) if x.now[t]["instr"] >= 0]
    did = [pd.CODES[c] for i, c in enumerate(late) if i == 0 or late[i - 1] != c]
    ok(did == [pd.PICK, *items], f"停满以后依次做了 {did}")
    ok([w for t, w in x.mid.issued if t >= at][-len(items) - 1:] == [pd.PICK, *items] and len(x.mid.issued) == 2 + (old == WITH and at == S) + 1 + len(items), f"下达 {x.mid.issued}")
    ask = [e for e in x.events if e.kind == "ask" and e.step > at]
    f = x.inner.f
    ok(len(ask) == 1 and f is not None and ask[0].step == f + 10 and f >= 300 and ask[0].instruction == new and ask[0].info["finished"] == [], "拿稳以后问一次")
    ok(f is not None and (x.col("hold")[f:ANSWER] == 1).all() and not any(f <= c < ANSWER for c in x.calls) and np.abs(np.array(x.p[f + 3:ANSWER + 1]) - x.p[f]).max() < 1e-9, "没答之前停着不动")
    done = [e for e in x.events if e.kind == "done" and e.instruction == new and e.step > at]
    ok(len(done) == 1 and done[0].step >= 389 and (done[0].info["why"], done[0].info["finished"], done[0].info["place"]) == ("complete", items, "盘子"), f"报做完 {[(e.step, e.info['finished']) for e in done]}")
    n = 1 + (old == WITH and at == S) + 1 + len(items)              # 从 0 数：第一轮拿、放（、开炉子），第二轮拿、放（、开炉子）；多一次就是重复开始了
    ok(x.inner.n == n, f"动作阶段到第 {x.inner.n} 个，应为 {n}")
    log = [y for y in x.mid.log if y["what"] == "ready" and y["step"] == S]
    up = [e.step for e in x.events if e.kind == "ready" and e.step == S]
    if at < S:                                                      # 排了队的：日志里有一条带 then 的，上层看不到
        ok(len(log) == 1 and log[0]["info"]["then"] == pd.PICK and not up, "旧任务停满：记进日志，不报给上层")
    else:                                                           # 停满以后才来的：旧卡片还有下一件的，自己接；没有的，照旧报给上层
        ok((len(log), len(up)) == ((1, 0) if old == WITH else (0, 1)), "正常停满：照旧")
    return bad


def grid():
    return [(old, new, at, lift) for old in (WITH, WITHOUT) for new in (WITH, WITHOUT) for at in (129, 130, S - 1, S) for lift in (X, None)]


def readys(code, mem):
    """32 种情形各跑一遍 → {情形: 问题列表}。"""
    out = {}
    for old, new, at, lift in grid():
        try:
            out[old, new, at, lift is not None] = ready_faults(second(old, new, at, lift, mem, code), old, new, at)
        except IndexError:
            out[old, new, at, lift is not None] = ["报错 IndexError"]
    return out


# ======================================================================
def lock_items(mem):
    out, old = [], ad.before(BEFORE)[0]

    def add(name, checks):
        out.append((name, all(ok for ok, _ in checks), "；".join(("" if ok else "✗ ") + s for ok, s in checks)))
    tell = lambda d: "；".join(f"{k}：{v[0]}" for k, v in d.items() if v)[:300]
    now, then = locks(pw, mem), locks(old, mem)
    add("没退开以后锁住：再来什么都停在原地、再交还一次", [(not tell(now) and len(now) == 23, f"{len(now)} 种：明说、照卡片各试了" + "、".join(n for n, _ in CASES) + f"，还有当场说、连说三次、抬的途中已经排了一句（照卡片时排指令、排技能名、说不认识的名字各一种）。有问题的 {sum(map(bool, now.values()))} 种 {tell(now)}")])
    add("改之前的代码，这些都查得出", [(all(then.values()), f"{len(then)} 种里查出 {sum(map(bool, then.values()))} 种；例如" + "，".join(f"{k}——{then[k][-1]}" for k in ("明说：换说拿起碗", "照卡片：说不认识的名字")))])
    bad = reset_faults(pw, mem)
    add("新一轮 reset 才解开", [(not bad, f"明说、照卡片：reset 以后和全新的一份逐步相同，照常抬、照常移位 {bad or ''}")])

    # 别的交还原因：照旧，和改之前逐步相同
    dip = lambda *bad: base.Script(up=lambda t: 0.0 if t < 20 else 0.0 if t - 20 in bad else 0.05, preds={5: base.late(120), 9: base.late(420), 8: base.late(10 ** 6)})
    never = lambda until: base.Script(grip=lambda t: 1.0 if t > until else -1.0, preds={5: base.late(420)})
    cases = {"没拿起来": (never(300), {}, 300), "头一窗没把握": (dip(5), {}, 30), "中途没把握": (dip(*range(30, 40)), {}, 59), "末一窗没把握": (dip(75), {100: TOP}, 100), "放超时": (base.Script(preds={9: base.late(420)}), {100: TOP}, 340), "开炉子超时": (dip(), {100: TOP, S: pd.STOVE}, None)}
    n, wrong = 0, []
    for name, (sc, more, end) in cases.items():
        for words in ((pd.PICK, PLATE), (pd.STOVE, pd.PICK)):
            for slot, first in ((None, {0: pd.PICK, **more}), (mem, {0: WITH, **({100: "柜顶"} if more else {})})):
                for lift in (X, None):
                    at = end or 600
                    said = {**first, at + 5: words[0], at + 60: words[1]}
                    a, b = (Drive(said, sc=sc, slot=slot, lift_off=lift, code=code, until=at + 120) for code in (pw, old))
                    n += 1
                    hit = [e for e in a.events if e.kind == "handback" and e.step <= at]
                    wrong += [] if alike(a, b) and not a.inner.locked and hit and hit[0].info["why"] != "not_clear" and (a.col("sampled")[at + 5:].any() or (a.col("phase")[at + 5:] >= 0).any()) else [f"{name} {words} {'照卡片' if slot else '明说'}"]
    add("别的交还原因不锁", [(not wrong, f"{'、'.join(cases)}，各在交还以后再说两句，明说和照卡片、开关两态，共 {n} 种：照旧接着做，和改之前逐步相同，不同 {len(wrong)} {wrong[:3] or ''}")])

    o = loop(Stubborn())
    c = [(o["finish"] == "gave_up" and [(e["step"], e["info"]["why"]) for e in o["events"] if e["kind"] == "handback"] == [(STOPPED + 5 * i, "not_clear") for i in range(4)], "上层每隔 5 步再说一句：每次当场交还，循环照常往下走")]
    try:
        loop(Stubborn(each=True))
        c.append((False, "同一步反复重发：没有报错"))
    except RuntimeError:
        c.append((True, "同一步里反复重发：撞上循环的 100 次上限，报错。上层不要这样写"))
    add("经过真的运行循环", c)
    return out


def ready_items(mem):
    out, old = [], ad.before(BEFORE)[0]

    def add(name, checks):
        out.append((name, all(ok for ok, _ in checks), "；".join(("" if ok else "✗ ") + s for ok, s in checks)))
    now, then = readys(pw, mem), readys(old, mem)
    tell = [f"{k}：{v[0]}" for k, v in now.items() if v]
    add("停着的时候说技能名：真的从拿起做起", [(not tell and len(now) == 32, f"旧卡片、新卡片各两种 × 第 129（报做完那步）、130（停的第 1 步）、188（最后一步）、189 步（恰好停满，那步的事报过以后才说）× 开关两态，共 {len(now)} 种：先拿起，再问，没答不动，答了才放，报做完时每件都做过；没有重复开始。有问题的 {len(tell)} 种 {tell[:2] or ''}")])
    queued = {k: v for k, v in then.items() if k[2] < S}
    boom = sum("IndexError" in v[0] for v in queued.values() if v)
    add("改之前的代码，停满之前说的都查得出", [(all(queued.values()) and boom == sum(k[1] == WITHOUT for k in queued) and any("报做完" in y for v in queued.values() for y in v), f"{len(queued)} 种里查出 {sum(map(bool, queued.values()))} 种，其中没有下一件的新卡片 {boom} 种直接报错（IndexError）；停满以后才说的 {len(then) - len(queued)} 种，改之前就是对的，有问题的 {sum(bool(v) for k, v in then.items() if k[2] == S)} 种")])

    # 说原子指令、正常接下一件、停满以后才说：和改之前逐步相同
    n, wrong, seen = 0, [], 0
    for card in (WITH, WITHOUT):
        for lift in (X, None):
            for said in ({}, *({at: w} for at in (129, 130, S - 1, S) for w in (pd.STOVE, PLATE, pd.PICK)), {S: WITH, ANSWER: "盘子"}, {S: WITHOUT, ANSWER: "盘子"}, {130: PLATE, 150: pd.STOVE}):
                a, b = (Drive({0: card, 100: "柜顶", **said}, sc=two_rounds(), slot=mem, lift_off=lift, code=code, until=420) for code in (pw, old))
                n, wrong = n + 1, wrong + ([] if alike(a, b) else [(card, said)])
                word = next(iter(said.values()), None)
                if said and next(iter(said)) < S and word not in (WITH, WITHOUT):
                    seen += [(e.step, e.info["then"]) for e in a.events if e.kind == "ready"][:1] == [(S, list(said.values())[-1])]
    c = [(not wrong, f"照卡片的执行器 {n} 种，不同 {len(wrong)} {wrong[:2] or ''}"), (seen == 40, f"其中停满之前说原子指令的 {seen} 种，ready 照旧报给上层，带着那一句")]
    n, wrong = 0, []
    for lift in (X, None):
        for said in ({S: pd.STOVE}, *({at: w} for at in (129, 130, S - 1) for w in (pd.STOVE, PLATE, pd.PICK))):
            a, b = (Drive({0: pd.PICK, 100: TOP, **said}, sc=two_rounds(), lift_off=lift, code=code, until=420) for code in (pw, old))
            n, wrong = n + 1, wrong + ([] if alike(a, b) else [said])
    c.append((not wrong, f"不包执行器 {n} 种，不同 {len(wrong)}"))
    add("停的时候说原子指令、正常接下一件，和改之前逐步相同", c)
    diff, m = [], 0
    for i in range(60):
        sc, k, region, lid = ad.chance(500 + i)
        run = (ad.ON, ad.OFF)[i % 2]
        task, memory = (ad.spoken(k, i), None) if i % 3 else (ad.card_of(k, i), mem)
        kw = {"lift_off": X} if run is ad.ON else {}
        a, b = ad.play(run, sc, task, memory, region, lid), ad.play(lambda *q, kw=kw: old.run_pickwait(*q, **kw), sc, task, memory, region, lid)
        diff, m = diff + ([] if ad.same(a, b) else [i]), m + a[0]["steps"]
    add("上层照常说话的回合，和改之前逐步相同", [(not diff, f"60 个随机剧本，明说、照卡片，开关两态，{m:,} 步，不同 {len(diff)}")])
    return out


def items(tmp):
    """→ [(名称, 过不过, 看到了什么)]。tmp：可以随便写的空目录。"""
    mem = teach(Path(tmp) / "sys")
    return lock_items(mem) + ready_items(mem)


def main():
    with tempfile.TemporaryDirectory() as d:
        res = items(d)
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    assert rs.S == S
    main()
