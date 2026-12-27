"""新入口 · 乙的合成检查和假批次（docs/gen2/new_entry.md 第 11 节第 3 条、补充第 5 节、"要补的一处漏洞""要补的第二处漏洞""按第一次 Ctrl+C 要退得掉"），不开仿真。

    python -m cerebel.evaluation.entry_b_synth
真的装配（entry_rig）、真的传话（upper/relay）、真的执行器和运行循环；场景和策略是假的（Play）：正在做哪句，就照哪句做得成。
写法同 stopgo_synth：每条检查 → 问题列表（CHECKS），先在真代码上应当一个问题都没有；再把每条规矩故意弄错一次（FAULTS），同一批检查应当查得出。
时间（从说"备餐"那一步数）：20 抓到，30 问放哪儿；答了以后第 12 步张爪，第 24 步报放好，再 60 步停满，再 20 步退开，移位，开炉子。
"""
import atexit
import copy
import json
import os
import shutil
import signal
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from functools import cache
from itertools import product
from multiprocessing import Pool
from pathlib import Path
from unittest import mock

import numpy as np

from cerebel.evaluation import adopt_synth as ad
from cerebel.evaluation import entry_b as eb
from cerebel.evaluation import entry_b_design as bd
from cerebel.evaluation import entry_b_script as es
from cerebel.evaluation import entry_b_stats as bs
from cerebel.evaluation import entry_rig as rg
from cerebel.evaluation import pickwait as pw
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation import stopgo as sg
from cerebel.evaluation import stopgo_b as sb
from cerebel.evaluation import stopgo_b_design as gd
from cerebel.evaluation import stopgo_b_synth as sy
from cerebel.evaluation import stopgo_fix_synth as fix
from cerebel.evaluation import stopgo_synth as syn
from cerebel.evaluation.entry_flow import ENTRY
from cerebel.evaluation.pickwait_flow import FLOW
from cerebel.evaluation.redirect_design import GOAL, NAMES, SOURCES, TEXT
from cerebel.protocols import CONTINUE, Command
from cerebel.runtime.cards import CardStore, slot_form
from cerebel.runtime.pause import Pausable
from cerebel.runtime.pickwait import HoldMiddle
from cerebel.upper import relay as rl
from cerebel.upper.relay import Relay, State

STOVE_AT, TOP, PLATE = (TEXT[k] for k in SOURCES)
FIRE, PICK, DRAWER = pd.STOVE, pd.PICK, rg.SAY["打开上层抽屉"]
ASK, DONE, AWAY = 30, 24, 80                                        # 说"备餐"以后第几步问；答了以后第几步报放好；放好以后第几步退开
HINT, LOCKED, BUSY = rl.NO_WORK, rl.LOCKED, "在暂停"


# ======================================================================
# 假场景：正在做哪句，就照哪句做得成
# ======================================================================
class Play(base.World):
    """碗：拿起的第 19 步以后合着爪就起来；手里有碗的时候张爪，碗就落下（不是在放，就记进 fell）。谓词：做了 15 步以后成立；放到一个地方，别的地方就不成立了。shaky：第几步读数不稳。place：放的第几步张爪、第几步成立；need：别的第几步成立。"""

    def __init__(self, shaky=(), never=(), place=(12, 15), need=15):
        super().__init__(base.Script())
        self.shaky, self.never, self.core, self.place, self.need = set(shaky), set(never), None, place, need
        self.shout = lambda n: None                                 # 第 n 步走到一半时说话（别的线程喊的就可能落在这时候）

    def reset(self, init=None, seed=None, fixtures=None):
        self.high, self.n, self.made, self.fell, self.seed = 0.0, 0, [], [], seed
        return super().reset(init, seed)

    def _state(self):
        s = super()._state()
        s["obj_pos"][0, 2] = self.sc.z0 + self.high
        s["gripper_qpos"] = np.zeros(2) if self.n in self.shaky else np.array([0.005, -0.005])
        return s

    def step(self, cmd):
        self.n += 1
        self.shout(self.n)
        c = self.core
        if cmd[6] > 0 and c.text == PICK and c.picking and c.instr_step >= 19:
            self.high = 0.05
        elif cmd[6] < 0 and self.high:
            self.high = 0.0
            if c.text not in TEXT.values():
                self.fell.append((self.n, c.text))
        return super().step(cmd)

    def check(self, goal):
        text = goal if isinstance(goal, str) else FIRE if goal == pd.STOVE_GOAL else next(TEXT[k] for k in SOURCES if GOAL[k] == goal)
        c = self.core
        if text not in self.made and text not in self.never and c is not None and c.text == text and c.instr_step >= (self.place[1] if text in TEXT.values() else self.need):
            self.made = [x for x in self.made if not (text in TEXT.values() and x in TEXT.values())] + [text]
        return text in self.made

    try_check = check


class Act:
    """手不动；爪子照正在做的那句：拿起第 15 步起合，放第 12 步起张，别的一直张着。"""

    def __init__(self, world, n):
        self.world, self.n, self.calls = world, n, []

    def predict_action(self, obs, generator=None):
        import torch
        c = self.world.core
        self.calls.append(self.world.n)
        a = torch.randn((1, self.n, 7), generator=generator) * 0
        a[0, :, -1] = torch.tensor([1.0 if c.text == PICK and c.instr_step + i + 1 >= 15 or c.text in TEXT.values() and c.instr_step + i + 1 < self.world.place[0] else -1.0 for i in range(self.n)])
        return {"action": a}


def kit_of(w):
    kit = base.kit_of(w)
    kit.policy = Act(w, kit.cfg.n_action_steps)
    kit.goals.update({t: t for t in rg.OTHERS.values()})
    kit.regions = {t: ad.LOW for t in kit.goals}
    return kit


class Talk:
    """照时刻表走一轮。when：{第几步的 on_tick: [话，或者 (地方, 票)]}；late：{第几步结清以后: [话]}；half：{第几步走到一半: [话]}。走满 until 步就停。"""

    def __init__(self, root, first, when=None, late=None, until=330, half=None, shaky=(), never=(), relay=None, seed=7, edit=None, world=None, middle=pw.Recorded, on_step=None):
        self.w = w = world or Play(shaky, never)
        kit = kit_of(w)
        state = w.reset(seed=seed)
        self.rig = rig = rg.assemble(kit, w, root, lambda t: w.check(kit.goals[t]), middle=eb.Wide)
        w.core = self.core = rig.core
        if edit is not None:
            edit(rig)
        self.r = r = relay or eb.Timed(rig.words, {})
        r.when = {k: list(v) for k, v in (when or {}).items()}
        w.shout = lambda n: [r.say(x) for x in (half or {}).get(n, ())]
        self.live = []                                              # 停着、停还没处理完的时候，手里有没有还能用的票
        for x in [first] if isinstance(first, str) else first or ():
            r.say(x)

        def look(k, now):
            if (r._paused or r._pend) and r._s.ticket is not None:
                self.live.append(k)
            if on_step is not None:
                on_step(k, self)
        self.out = rg.drive(rig, r, w, state, seed, late=late, on_step=look, max_steps=until)
        self.told, self.mid = r.told, rig.mid
        self.did = [(c["step"], c["instruction"]) for c in self.out["commands"] if c["kind"] == "instruct"]
        self.cmds = np.array(w.cmds)

    kinds = property(lambda self: [t["kind"] for t in self.told])

    def said(self, text, kind=None):
        return [t["step"] for t in self.told if text in t["text"] and kind in (None, t["kind"])]

    def back(self, word, i=0):
        """第 i 次说这句话，回了哪几种。"""
        n = [h["i"] for h in self.r.heard if h["text"] == word][i]
        return [t["kind"] for t in self.told if t["word"] == n]

    def made(self, *texts):
        return self.w.made == list(texts)

    def still(self, a, b=None):
        """第 a 步之后手没动，爪子没有发过命令。"""
        return not np.abs(self.cmds[a:b]).any()


def say(bad, tag=""):
    return lambda cond, what: None if cond else bad.append(f"{tag}{what}")


# ======================================================================
# 听
# ======================================================================
def hearing(root):
    """词表：每个词都认得，行首行尾的空白和标点不管；别的都听不懂。先认控制的，再认口令、地方名、短句。"""
    bad = []
    ok, w = say(bad), rg.assemble(kit_of(Play()), Play(), root, lambda t: False).words
    table = {**dict.fromkeys(("停", "停下", "停一下", "停住"), "stop"), "取消": "cancel", "继续": "go", "重来": "again", "退出": "quit", "备餐": "phrase", **dict.fromkeys(("炉子", "柜顶", "盘子"), "place"), **dict.fromkeys(("只放到炉子", "只放到柜顶", "只放到盘子"), "only"),
             **dict.fromkeys(("拿起碗", "放到炉子", "放到柜顶", "放到盘子", "打开炉子", "打开中层抽屉", "打开上层抽屉", "把碗放进上层抽屉", "把酒瓶放到柜顶", "把酒瓶放到酒架", "把盘子推到炉子前", "把奶酪放进碗里"), "say"), **dict.fromkeys(("换成盘子", "换成放到柜顶", "换成只放到炉子", "换成打开上层抽屉"), "swap"),
             **dict.fromkeys(("开饭", "停车", "换成", "换成备餐", "换成开饭", "盘", "放到桌上", "继续吧", "stop", "放 到盘子", "不停"), "?")}
    for x, kind in table.items():
        for y in (x, f"  {x}。", f"“{x}！”", f"\t{x}\n"):
            ok(w.parse(y)[0] == kind, f"“{y}”认成 {w.parse(y)}，应为 {kind}")
    ok(w.parse("换成，盘子。") == ("swap", "盘子") and {k for k, v in table.items() if v in ("say", "only")} == {*rg.SAY, *rg.ONLY}, "换成后面的标点；或者词表多了少了")
    whole = {"拿起碗": PICK, "放到炉子": STOVE_AT, "放到柜顶": TOP, "放到盘子": PLATE, "打开炉子": FIRE, "打开中层抽屉": "open the middle drawer of the cabinet", "打开上层抽屉": "open the top drawer of the cabinet", "把碗放进上层抽屉": "put the bowl in the top drawer of the cabinet", "把酒瓶放到柜顶": "put the wine bottle on top of the cabinet",
             "把酒瓶放到酒架": "put the wine bottle on the rack", "把盘子推到炉子前": "push the plate to the front of the stove", "把奶酪放进碗里": "put the cream cheese in the bowl"}
    ok(rg.SAY == whole and rg.ONLY == {"只" + k: v for k, v in whole.items() if k in ("放到炉子", "放到柜顶", "放到盘子")} and w.answers == {pd.SKILL: {STOVE_AT: "炉子", TOP: "柜顶", PLATE: "盘子"}}, "短句对应的整句")
    for x, text in whole.items():                                   # 手里空着，每一句都直接做
        t = Talk(root, x, until=3)
        ok(t.did == [(0, text)] and t.back(x) == ["ok"], f"“{x}”下达了 {t.did}，回 {t.back(x)}")
    # 第一句就听不懂、一上来就被拒：接着等，手不动，不退出；过一会儿再说照样做
    t = Talk(root, "开饭", {40: ["备餐"]}, until=90)
    ok(t.back("开饭") == ["unknown"] and t.still(0, 40) and t.did == [(40, pd.SKILL)] and t.said("放到哪儿？") == [40 + ASK] and t.out["finish"] == "max_total_steps", f"第一句听不懂：{t.did}，{t.kinds}")
    t = Talk(root, None, {25: ["拿起碗"]}, until=80)
    ok(t.still(0, 25) and t.did == [(25, PICK)] and t.said("放到哪儿？") == [25 + ASK], "一直没人说话：该停在原地等")
    gone = lambda rig: setattr(rig.ex, "store", CardStore("/没有这个目录"))
    t = Talk(root, "备餐", {10: ["拿起碗"]}, until=60, edit=gone)
    ok(t.back("备餐") == ["no"] and t.out["events"][0]["info"].get("asked") is None and t.did == [(0, pd.SKILL), (10, PICK)] and t.r._s.card is None and t.said("放到哪儿？") == [10 + ASK], f"一上来就被拒（执行器自己回的，没有 asked）：{t.told[:3]}")
    t = Talk(root, "备餐", until=2, edit=gone)
    ok(t.r._s == State() and t.r._snap is None and t.r._word is None, f"一上来就被拒：传话这边该当场退回去，还记着 {t.r._s}")
    return bad


def answering(root):
    """答放哪儿：说地方、说"放到盘子"都算回答，卡片接着做；说"只放到盘子"，只做这一句。三个去向；没卡片的只放。还没被拒才说"接着做""后面的不做了"。"""
    bad = []
    for name, whole in rg.PLACES.items():
        for word, did, then in ((name, name, True), (f"放到{name}", name, True), (f"只放到{name}", whole, False)):
            t, ok = Talk(root, "备餐", {33: [word]}, until=330), say(bad, f"备餐，问了说“{word}”：")
            ok(t.did == [(0, pd.SKILL), (33, did)] and t.made(whole, *([FIRE] if then else [])) and not t.w.fell, f"{t.did}，做成 {t.w.made}")
            ok(t.back(word) == ["ok"] and t.said("之后接着做备餐" if then else "备餐后面的不做了") == [34] and not t.said("后面的不做了" if then else "接着做"), f"{[x['text'] for x in t.told]}")
            ok(t.kinds.count("clear") == 1 and t.said("放好了，手也退开了" if then else "手退开了") == [33 + DONE + AWAY] and (t.said("放好了，等手退开") == [] if then else t.said("放好了，等手退开") == [33 + DONE]) and bool(t.said("备餐做完了")) == then, f"{[x['text'] for x in t.told]}")
            t, ok = Talk(root, "拿起碗", {33: [word]}, until=330), say(bad, f"拿起碗，问了说“{word}”：")
            ok(t.did == [(0, PICK), (33, whole)] and t.made(whole) and not t.said("备餐") and t.said("放好了，等手退开") == [33 + DONE], f"{t.did}，{[x['text'] for x in t.told]}")
    # 没在问：不猜，照整句
    t = Talk(root, "备餐", {33: ["柜顶"], 40: ["放到盘子"]})
    say(bad)(t.did[-1] == (40, PLATE) and t.made(PLATE) and t.said("只做“放到盘子”，备餐后面的不做了") == [41], f"放的路上说放到盘子：{t.did}，{[x['text'] for x in t.told]}")
    t = Talk(root, "备餐", {33: ["取消"], 60: ["放到盘子"]})
    say(bad)(t.did[-1] == (60, PLATE) and t.made(PLATE) and not t.said("接着做") and not t.said("后面的不做了"), f"取消以后说放到盘子：{t.did}")
    t = Talk(root, None, {5: ["放到盘子"]})
    say(bad)(t.did == [(5, PLATE)] and t.made(PLATE) and not t.said("备餐"), f"没有卡片说放到盘子：{t.did}")
    # 单说地方名：闲着、放的路上都只回一句
    t, y = Talk(root, "打开上层抽屉", {60: ["盘子"]}, until=120), Talk(root, "打开上层抽屉", until=120)
    say(bad)(t.back("盘子") == ["whole"] and t.did == [(0, DRAWER)] and t.said("请说整句，比如“放到盘子”") == [60] and t.cmds.tobytes() == y.cmds.tobytes(), "闲着单说盘子")
    t, y = Talk(root, "备餐", {33: ["柜顶"], 40: ["盘子"]}), Talk(root, "备餐", {33: ["柜顶"]})
    say(bad)(t.back("盘子") == ["whole"] and t.cmds.tobytes() == y.cmds.tobytes() and t.made(TOP, FIRE), "放的路上单说盘子")
    # 换了别的活：先记着的早答用不上了，要说一声
    t = Talk(root, "备餐", {4: ["盘子"], 8: ["打开上层抽屉"]}, until=100)
    say(bad)(t.did == [(0, pd.SKILL), (8, DRAWER)] and t.back("盘子") == ["early", "void"] and t.said("备餐后面的不做了") == [9] and t.made(DRAWER), f"先记着盘子，又换了别的活：{[x['text'] for x in t.told]}")
    return bad


def twins(root):
    """卡片里有两个地方名都是盘子：对得上不止一个，不猜，照整句；说地方名照旧。"""
    bad, real = [], CardStore.resolve_slots                         # 现在的卡片核验不许两个地方名填同一句：这里绕过它，只看传话这边怎么办
    with mock.patch.object(CardStore, "resolve_slots", lambda self, ref, atoms: (lambda q: replace(q, options={**q.options, "餐盘": PLATE}))(real(self, ref, atoms))):
        for word, did, made in (("放到盘子", PLATE, [PLATE]), ("放到柜顶", "柜顶", [TOP, FIRE]), ("盘子", "盘子", [PLATE, FIRE])):
            t = Talk(root, "备餐", {33: [word]})
            say(bad, f"两个地方名都是盘子，说“{word}”：")(t.did[-1] == (33, did) and t.w.made == made and bool(t.said("后面的不做了")) == (made == [PLATE]), f"{t.did}，{t.w.made}")
    return bad


def early(root):
    """正在拿、还没问就先说的：先记着，拿稳了自动答，占那一步的一句；说几次算最后一次。只管这一次拿起；停、取消就作废，回一声。没拿起来也作废。"""
    bad = []
    for word, did, made in (("盘子", "盘子", [PLATE, FIRE]), ("放到盘子", "盘子", [PLATE, FIRE]), ("只放到盘子", PLATE, [PLATE])):
        for t0 in (1, 5, 17, 25, 29):
            t = Talk(root, "备餐", {t0: [word]})
            say(bad, f"第 {t0} 步先说“{word}”：")(t.did == [(0, pd.SKILL), (ASK, did)] and t.w.made == made and t.back(word) == ["early", "ok"], f"{t.did}，{t.w.made}，回 {t.back(word)}")
        t = Talk(root, "拿起碗", {5: [word]})
        say(bad, f"没有卡片，先说“{word}”：")(t.did == [(0, PICK), (ASK, PLATE)] and t.made(PLATE), f"{t.did}")
    ok = say(bad)
    t = Talk(root, "备餐", {5: ["盘子"], 12: ["柜顶"], 14: ["放到炉子"]})
    ok(t.did[-1] == (ASK, "炉子") and t.back("盘子") == t.back("柜顶") == ["early", "void"] and t.made(STOVE_AT, FIRE), f"说了三次算最后一次：{t.did}")
    t = Talk(root, "备餐", {5: ["盘子"], ASK: ["柜顶"]})              # 自动补上的占了那一步：同一步说的柜顶轮到下一步，那时已经不在问
    ok(t.did == [(0, pd.SKILL), (ASK, "盘子")] and t.back("柜顶") == ["whole"] and t.said("请说整句") == [ASK + 1], f"问的那一步又说了一句：{t.did}，{t.told[-5:]}")
    for word in ("停", "取消"):
        t = Talk(root, "备餐", {5: ["盘子"], 12: [word], 60: ["继续"]}, until=170)
        ok(t.back("盘子") == ["early", "void"] and len(t.did) == 1 and (word == "取消" or t.said("放到哪儿？") != []), f"先记着，又说{word}：{t.did}，{t.kinds}")
    t = Talk(root, "备餐", {5: ["盘子"]}, until=340, edit=lambda rig: setattr(rig.core, "limits", {**rig.core.limits, "pick": 18}))
    ok(t.back("盘子") == ["early", "void"] and t.said("没拿起来") == [18] and len(t.did) == 1, f"没拿起来：{t.kinds}")
    # 早答只管这一次拿起
    t = Talk(root, "备餐", {5: ["盘子"], 8: ["取消"], 30: ["备餐"]}, until=120)
    ok(t.did == [(0, pd.SKILL), (30, pd.SKILL)] and t.kinds.count("ask") == 1 and t.r._s.ticket == 1 and "放到你说的地方" in next(x["text"] for x in t.told if x["kind"] == "cancelled"), f"取消以后再拿一次：{t.did}，{t.kinds}")
    return bad


def refusing(root):
    """被拒的话等于没说过：问着的还在问，卡片还是那张，票还能用；和没说过的一轮逐位相同；不许说"后面的不做了"。再答接得上。"""
    bad = []
    base_ = Talk(root, "备餐", {60: ["盘子"]})
    for word in ("打开炉子", "打开上层抽屉", "拿起碗", "备餐", "把盘子推到炉子前"):
        for after in ("盘子", "放到盘子"):
            t, ok = Talk(root, "备餐", {40: [word], 60: [after]}), say(bad, f"问着时插“{word}”，再说“{after}”：")
            ok(t.back(word, -1) == ["no"] and not t.said("后面的不做了") and t.cmds.tobytes() == base_.cmds.tobytes() and t.made(PLATE, FIRE) and t.kinds.count("ask") == 1, f"{t.back(word)}，{t.w.made}，{[x['text'] for x in t.told]}")
        t = Talk(root, "备餐", {40: [word], 60: [("盘子", 1)]})
        say(bad, f"问着时插“{word}”，票还能用：")(t.did[-1] == (60, "盘子") and t.made(PLATE, FIRE), f"{t.did}，{t.kinds}")
    # 放的路上、还没抓到、正在松手时说不该接的：照旧做，后面的还在
    for t0, why in ((17, "还没确认"), (40, "只能说放到哪儿"), (46, "手可能还在碗里")):
        when = {t0: ["打开上层抽屉"], **({33: ["柜顶"]} if t0 > 33 else {60: ["柜顶"]})}
        t = Talk(root, "备餐", when)
        say(bad, f"第 {t0} 步说打开上层抽屉：")(t.back("打开上层抽屉") == ["no"] and t.said(why) == [t0] and t.made(TOP, FIRE) and not t.w.fell and not t.said("后面的不做了"), f"{t.w.made}，{[x['text'] for x in t.told]}")
    # 答的时候碗不稳：被拒，还在问，稳了再答就接
    t = Talk(root, "备餐", {42: ["放到盘子"], 60: ["放到盘子"]}, shaky=(40,))
    say(bad)(t.back("放到盘子") == ["no"] and t.back("放到盘子", 1) == ["ok"] and t.made(PLATE, FIRE) and t.said("接着做备餐") == [61], f"不稳的时候答：{[x['text'] for x in t.told]}")
    t = Talk(root, "备餐", {42: ["只放到盘子"], 60: ["盘子"]}, shaky=(40,))
    say(bad)(t.back("只放到盘子") == ["no"] and not t.said("后面的不做了") and t.made(PLATE, FIRE), "不稳的时候说只放到盘子，被拒，卡片该还在")
    # 停满、抬手的时候说：先记着，退开以后做
    for t0 in (33 + DONE + 5, 33 + DONE + 59, 33 + DONE + 70):
        t = Talk(root, "备餐", {33: ["柜顶"], t0: ["打开上层抽屉"]})
        say(bad, f"第 {t0} 步（停满、抬手）说打开上层抽屉：")(t.back("打开上层抽屉") == ["ok"] and t.made(TOP, DRAWER) and t.said("备餐后面的不做了") == [t0 + 1] and t.said("放好了，手也退开了") == [33 + DONE + AWAY], f"{t.w.made}，{[x['text'] for x in t.told]}")
    return bad


# ======================================================================
# 票
# ======================================================================
def tickets(root):
    """慢上层：拿着没用掉的票按时答，接；别的票、没票、不是地方名，都不收，都没有动静。每种作废各来一次：有人答了、换了地方、换了别的活、停、取消（含同一步）、报做完、交还、重来。号一直往上加。"""
    bad = []
    ok = say(bad)
    quiet = lambda t, y: t.cmds.tobytes() == y.cmds.tobytes()
    t = Talk(root, "备餐", {50: [("盘子", 1)]})
    ok(t.did[-1] == (50, "盘子") and t.made(PLATE, FIRE) and t.back("盘子") == ["ok"], f"按时答：{t.did}")
    t = Talk(root, "拿起碗", {50: [("盘子", 1)]})
    ok(t.did[-1] == (50, PLATE) and t.made(PLATE), "没有卡片，按时答")
    still = Talk(root, "备餐", until=120)
    for x, kind in ((("盘子", None), "no_ticket"), (("取消", 1), "slow_only_places"), (("停", 1), "slow_only_places"), (("放到盘子", 1), "slow_only_places"), (("打开上层抽屉", 1), "slow_only_places"), (("盘子", 0), "stale"), (("盘子", 2), "stale")):
        t = Talk(root, "备餐", {50: [x]}, until=120)
        ok(t.back(x[0]) == [kind] and quiet(t, still) and t.did == [(0, pd.SKILL)] and t.r._s.ticket == 1, f"慢上层说 {x}：{t.back(x[0])}，{t.did}")
    t = Talk(root, "备餐", {20: [("盘子", None)], 50: [("取消", 1)], 60: ["柜顶"]})
    ok(t.made(TOP, FIRE), "慢上层乱说以后，人答的照旧")
    old = {"有人答了": ({33: ["柜顶"], 40: [("盘子", 1)]}, [TOP, FIRE]), "同一步人先答": ({33: ["柜顶", ("盘子", 1)]}, [TOP, FIRE]), "换了别的活": ({33: ["只放到柜顶"], 40: [("盘子", 1)]}, [TOP]), "停过再继续，换了地方": ({33: ["停"], 56: ["换成柜顶"], 62: [("盘子", 1)]}, [TOP, FIRE]), "停过再继续": ({33: ["停"], 60: ["继续"], 65: [("盘子", 1)], 70: [("柜顶", 2)]}, [TOP, FIRE]),
           "取消": ({33: ["取消"], 60: [("盘子", 1)]}, []), "取消的同一步": ({33: ["取消", ("盘子", 1)]}, []), "停着": ({33: ["停"], 40: [("盘子", 1)]}, []), "报做完": ({33: ["柜顶"], 230: [("盘子", 1)]}, [TOP, FIRE]), "拿第二次，还没问": ({33: ["取消"], 60: ["只放到柜顶"], 170: ["备餐"], 180: [("盘子", 1)]}, [TOP])}
    for name, (when, made) in old.items():
        t = Talk(root, "备餐", when, until=196 if name.startswith("拿第二次") else 330)
        ok(t.back("盘子") == ["stale"] and t.w.made == made and not any(i == "盘子" or i == PLATE for _, i in t.did), f"旧票（{name}）：回 {t.back('盘子')}，做成 {t.w.made}，下达 {t.did}")
    t = Talk(root, "备餐", {60: [("盘子", 1)]}, shaky=range(40, 55), until=120)      # 停着等的时候连续 10 步不稳：里面交还
    ok(t.said("没拿稳") != [] and t.back("盘子") == ["stale"], f"交还以后的旧票：{t.kinds}")
    # 被拒的换不动票；停着真的换成了才作废
    t = Talk(root, "备餐", {33: ["换成盘子"], 40: [("柜顶", 1)]})
    ok(t.said("没换成：没有停着，先说停") == [34] and t.did[-1] == (40, "柜顶") and t.made(TOP, FIRE), f"没停着就说换：{[x['text'] for x in t.told]}")
    # 停在哪一步，停着的时候手里都没有还能用的票
    for t0 in range(18, 46):
        for how in ("when", "late"):
            t = Talk(root, "备餐", until=80, **{how: {t0: ["停"]}})
            ok(not t.live, f"第 {t0} 步停（{how}），停着时手里还有票：第 {t.live[:3]} 步")
    # 停着才报拿稳：先记下要问，继续以后才问、才发票
    t = Talk(root, "备餐", {24: ["停"], 60: ["继续"], 70: ["盘子"]})
    ok(t.said("继续以后再问") == [ASK] and t.said("放到哪儿？") == [61] and t.r._no == 1 and t.made(PLATE, FIRE), f"停着才拿稳：{[(x['step'], x['text']) for x in t.told]}")
    # 慢上层自己接回调
    got = []
    r = eb.Timed(rg.assemble(kit_of(Play()), Play(), root, lambda t: False).words, {}, on_ask=lambda n, where: got.append((n, where)))
    Talk(root, "备餐", {33: ["停"], 60: ["继续"]}, relay=r, until=80)
    ok(got == [(1, ["炉子", "柜顶", "盘子"]), (2, ["炉子", "柜顶", "盘子"])], f"发票的时候告诉慢上层：{got}")
    return bad


# ======================================================================
# 停、取消、继续、换
# ======================================================================
def stopping(root):
    """停、取消不排队：它们以前说的、还没轮到的作废，逐句回一声；以后说的等真的停下了再处理。继续、换照旧。同一步说几句，次序不乱。"""
    bad = []
    ok = say(bad)
    for t0 in (3, 17, 25, 40, 50, 80, 120, 145, 165):
        for how in ("when", "late"):
            kw = {how: {t0: ["停"]}}
            kw["when"] = {33: ["盘子"], **kw.get("when", {})} if t0 != 33 else kw.get("when", {})
            t = Talk(root, "备餐", until=t0 + 60, **kw)
            e = next((e for e in t.out["events"] if e["kind"] == "paused"), None)
            ok(e is not None and e["step"] == t0 and t.mid.mode == "paused" and t.back("停") == ["pressed"] and t.said("停住了") != [] and (t.still(t0) or t0 == 25), f"第 {t0} 步停（{how}）：{e}")
    # 停以前说的作废，以后说的等停下了才处理
    t = Talk(root, "备餐", {33: ["打开炉子", "柜顶", "停", "盘子"]}, until=80)
    ok([t.back(x) for x in ("打开炉子", "柜顶", "盘子")] == [["void"], ["void"], ["no"]] and t.said(BUSY) == [34] and t.did == [(0, pd.SKILL)] and t.mid.mode == "paused", f"一口气说“打开炉子、柜顶、停、盘子”：{[(x['step'], x['text']) for x in t.told]}")
    t = Talk(root, "备餐", {3: ["取消", "打开上层抽屉"]}, until=80)
    ok(t.did == [(0, pd.SKILL), (4, DRAWER)] and t.made(DRAWER) and not t.w.fell, f"手里空着，同一步“取消、打开上层抽屉”：{t.did}")
    t = Talk(root, "备餐", {33: ["取消", "打开上层抽屉"], 60: ["放到盘子"]})
    ok(t.back("打开上层抽屉") == ["no"] and t.made(PLATE) and not t.w.fell, f"拿着碗，同一步“取消、打开上层抽屉”：{t.did}，{t.w.made}")
    t = Talk(root, "备餐", {33: ["柜顶"], 70: ["取消"], 100: ["取消", "打开上层抽屉"]}, until=160)
    ok(t.core.locked and t.back("打开上层抽屉") == ["locked"] and t.made(TOP) and t.still(70), f"锁住以后，同一步“取消、打开上层抽屉”：{t.kinds}")
    t = Talk(root, "备餐", {34: ["柜顶"], 45: ["停"], 70: ["继续", "停"]}, until=130)
    ok(t.mid.mode == "paused" and t.back("继续") == ["void"] and t.still(45), f"停着时一口气说“继续、停”：{t.mid.mode}，{t.kinds}")
    t = Talk(root, "备餐", {34: ["柜顶"], 45: ["停"], 70: ["停", "继续"]})
    ok(t.made(TOP, FIRE) and t.said("已经停着") == [71], f"停着时一口气说“停、继续”：{t.w.made}，{t.kinds}")
    t = Talk(root, "备餐", {34: ["柜顶"], 40: ["停", "取消", "盘子", "放到盘子"]})
    ok(t.back("停") == ["pressed"] and t.back("盘子") == ["whole"] and t.back("放到盘子") == ["no"] and t.said("不接：手里可能有碗") == [42] and t.made() and t.mid.mode == "still", f"“停、取消、盘子、放到盘子”：取消以后还要再查 10 步，这时说的不接：{t.did}，{[(x['step'], x['text']) for x in t.told]}")
    # 按了还没有回音又按一次：不再按，说的话不受影响
    t = Talk(root, "备餐", {3: ["取消"], 4: ["打开上层抽屉"]}, late={3: ["取消"]}, until=80)
    ok(t.did == [(0, pd.SKILL), (4, DRAWER)] and t.made(DRAWER) and [e["kind"] for e in t.out["events"]].count("cancelled") == 1, f"取消还没有回音又说取消：{t.did}")
    t = Talk(root, "备餐", {3: ["停"]}, half={4: ["取消", "打开上层抽屉"]}, until=80)      # 停已经生效、还没报，这时又说取消：后面的话要等取消也有了回音
    ok(t.did == [(0, pd.SKILL), (5, DRAWER)] and t.back("打开上层抽屉") == ["ok"] and t.made(DRAWER) and [e["kind"] for e in t.out["events"]][:2] == ["paused", "cancelled"], f"停还没有回音又说取消：{t.did}，{[(x['step'], x['text']) for x in t.told]}")
    t = Talk(root, "备餐", {3: ["取消"], 30: ["取消"], 40: ["打开上层抽屉"]}, until=100)
    ok(t.said("早就取消了") == [31] and t.made(DRAWER), f"取消以后再说取消：{t.kinds}")
    # 继续、换
    for t0 in (40, 120, 165):
        t = Talk(root, "备餐", {33: ["柜顶"], t0: ["停"], t0 + 30: ["继续"]}, until=400)
        ok(t.made(TOP, FIRE) and t.said("接着做") != [] and not t.said(HINT), f"第 {t0} 步停了再继续：{t.w.made}，{[x['text'] for x in t.told]}")
    for word, did, made in (("换成盘子", "盘子", [PLATE, FIRE]), ("换成放到盘子", PLATE, [PLATE]), ("换成只放到盘子", PLATE, [PLATE])):
        for when in ({33: ["柜顶"], 40: ["停"], 64: [word]}, {33: ["停"], 56: [word]}):
            t = Talk(root, "备餐", when, until=380)
            sw = [e["info"]["switched"] for e in t.out["events"] if e["kind"] == "unpaused"]
            ok(sw == [did] and t.w.made == made and bool(t.said("之后接着做备餐", "switched")) == (len(made) == 2) and bool(t.said("备餐后面的不做了", "switched")) == (len(made) == 1), f"停着{word}：换成 {sw}，做成 {t.w.made}，{[x['text'] for x in t.told]}")
    t = Talk(root, "拿起碗", {33: ["柜顶"], 40: ["停"], 64: ["换成盘子"]})
    ok(t.made(PLATE) and not t.said("备餐"), "没有卡片，停着换成盘子")
    t = Talk(root, "打开上层抽屉", {5: ["停"], 30: ["换成拿起碗"], 40: ["盘子"]}, until=200)
    ok(t.made(PLATE) and t.back("盘子") == ["early", "ok"], f"停着换成拿起碗，先说盘子：{t.w.made}，{t.kinds}")
    t = Talk(root, "备餐", {33: ["停"], 56: ["换成打开炉子"], 90: ["继续"], 100: ["盘子"]})
    ok(t.said("没换成：手里有碗") == [57] and t.made(PLATE, FIRE), f"停着换成不该接的：{[x['text'] for x in t.told]}")
    return bad


def paused(root):
    """停着的时候说普通的话：不接，回"在暂停"，不记，以后也不补；继续以后拿稳了照样问。盘子、放到盘子、只放到盘子都一样，问没问过都一样。"""
    bad = []
    for word in ("盘子", "放到盘子", "只放到盘子", "打开上层抽屉", "备餐", "拿起碗"):
        for t0, late in ((12, True), (33, False)):                  # 还在拿就停；问了才停
            t = Talk(root, "备餐", {t0: ["停"], t0 + 5: [word], t0 + 30: ["继续"], t0 + 90: ["柜顶"]}, until=400)
            ok = say(bad, f"第 {t0} 步停，停着时说“{word}”：")
            ok(t.back(word, -1) == ["no"] and t.said(BUSY) == [t0 + 5] and not t.said("后面的不做了"), f"回 {t.back(word)}，{[x['text'] for x in t.told]}")
            ok(t.made(TOP, FIRE) and t.did == [(0, pd.SKILL), (t0 + 90, "柜顶")] and t.said("放到哪儿？") == ([ASK + 30] if late else [ASK, t0 + 31]), f"继续以后：下达 {t.did}，问在 {t.said('放到哪儿？')}")
        # 说了停、还没真的停下，跟着说的：等停下了再处理，那时已经停着
        t = Talk(root, "备餐", {12: ["停", word]}, until=60)
        say(bad, f"“停、{word}”：")(t.back(word, -1) == ["no"] and t.said(BUSY) == [13] and len(t.did) == 1, f"{t.back(word)}，{t.told}")
    ok = say(bad)
    for word, made in (("盘子", [PLATE, FIRE]), ("放到盘子", [PLATE, FIRE]), ("只放到盘子", [PLATE])):
        t = Talk(root, "备餐", {12: ["停"], 40: ["继续", word]}, until=330)      # 停够了：继续先生效，下一步再处理，已经接着做了，还没问就算早答
        ok(t.back(word) == ["early", "ok"] and t.w.made == made and t.said("先记着") == [41], f"停够 20 步，一口气说“继续、{word}”：{t.back(word)}，{t.w.made}，{[(x['step'], x['text']) for x in t.told]}")
        t = Talk(root, "备餐", {12: ["停"], 20: ["继续", word], 90: ["柜顶"]}, until=330)      # 不够 20 步：还没生效
        ok(t.back(word) == ["no"] and t.said(BUSY) == [21] and t.said("接着做：") == [33] and t.made(TOP, FIRE), f"不够 20 步，一口气说“继续、{word}”：{t.back(word)}，{[(x['step'], x['text']) for x in t.told]}")
    t = Talk(root, "备餐", {33: ["停"], 45: ["放到盘子"], 60: ["继续"], 70: ["放到盘子"]})
    ok(t.back("放到盘子") == ["no"] and t.back("放到盘子", 1) == ["ok"] and t.said("接着做备餐") == [71] and t.kinds.count("ask") == 2 and t.made(PLATE, FIRE), f"停着说了不接，继续以后重新问，再说算回答：{[(x['step'], x['text']) for x in t.told]}")
    return bad


def nothing(root):
    """手上没有活时停、继续：停着又没锁，提示先说取消，取消以后接得上新话；锁住了，说只能重来。手上有活、没停过、取消以后说继续，都没有那句提示。"""
    bad = []
    ok = say(bad)
    t = Talk(root, "拿起碗", {33: ["放到炉子"], 150: ["停"], 175: ["继续"], 180: ["打开上层抽屉"], 190: ["取消"], 200: ["打开上层抽屉"]}, until=300)
    ok(t.said(HINT) == [176] and t.back("打开上层抽屉") == ["no"] and t.back("打开上层抽屉", 1) == ["ok"] and t.made(STOVE_AT, DRAWER) and not t.core.locked, f"手上没有活：{[(x['step'], x['text']) for x in t.told]}")
    t = Talk(root, "备餐", {33: ["柜顶"], 70: ["取消"], 100: ["停"], 125: ["继续"], 130: ["继续"]}, until=170)
    ok(t.core.locked and t.said(LOCKED, "locked") == [126, 131] and not t.said(HINT) and "锁住了" in next(x["text"] for x in t.told if x["kind"] == "cancelled"), f"锁住以后：{[(x['step'], x['text']) for x in t.told]}")
    for name, when, n in (("手上有活时停、继续", {33: ["柜顶"], 45: ["停"], 70: ["继续"]}, 0), ("没停过，正在放的时候说继续", {33: ["柜顶"], 45: ["继续"]}, 1), ("正在拿的时候说继续", {5: ["继续"], 60: ["柜顶"]}, 1)):
        t = Talk(root, "备餐", when)
        ok(t.made(TOP, FIRE) and not t.said(HINT) and not t.said("取消") and len(t.said("没有停着的活")) == n, f"{name}：{t.w.made}，{[x['text'] for x in t.told]}")
    t = Talk(root, "拿起碗", {3: ["取消"], 10: ["继续"], 20: ["打开上层抽屉"]}, until=100)
    ok(t.made(DRAWER) and not t.said(HINT), "取消以后说继续，再说新话")
    t = Talk(root, None, {5: ["继续"], 8: ["换成盘子"], 12: ["停"], 40: ["继续"], 45: ["取消"], 50: ["打开上层抽屉"]}, until=120)
    ok(t.said("没有停着的活") == [6] and t.said("没换成：没有停着，先说停") == [9] and t.said(HINT) == [41] and t.made(DRAWER), f"一句活都没说过：{[(x['step'], x['text']) for x in t.told]}")
    return bad


def locking(root):
    """锁住以后说什么都不动，都回"只能重来"；重来才行。"""
    bad = []
    for word in ("打开上层抽屉", "放到盘子", "拿起碗", "备餐", "只放到炉子"):
        t = Talk(root, "备餐", {33: ["柜顶"], 70: ["取消"], 100: [word]}, until=160)
        say(bad, f"锁住以后说“{word}”：")(t.core.locked and t.back(word, -1) == ["locked"] and t.still(70) and t.made(TOP), f"{t.back(word)}，{t.w.made}")
    r = Rounds(root, {1: {0: "备餐", 33: "柜顶", 70: "取消", 100: "重来"}, 2: {5: "打开上层抽屉", 60: "退出"}})
    say(bad)(r.finish == ["重来", "退出"] and r.made == [[TOP], [DRAWER]] and r.locked == [True, False], f"重来以后：{r.finish}，{r.made}，{r.locked}")
    # 没退开：交还，锁住
    t = Talk(root, "备餐", {33: ["柜顶"]}, until=200, world=Low())
    say(bad)(t.core.locked and t.said("手没有退开。" + LOCKED) == [33 + DONE + AWAY] and not t.said("手也退开了"), f"没退开：{[(x['step'], x['text']) for x in t.told]}")
    return bad


class Low(Play):
    """抬不起来的：手最多比起点高 3 厘米。"""

    def step(self, cmd):
        out = super().step(cmd)
        self.p[2] = min(self.p[2], 1.03)
        out["eef_pos"] = self.p.copy()
        return out


class Rounds:
    """照每轮的时刻表走几轮，传话的一直是同一个。between：{第几轮之后: [复位那会儿说的话]}。"""

    def __init__(self, root, plan, between=None):
        self.finish, self.made, self.locked, self.did, relay = [], [], [], [], None
        for n in sorted(plan):
            when = {k: [v] for k, v in plan[n].items() if k}
            if relay is None:
                relay = eb.Timed(rg.assemble(kit_of(Play()), Play(), root, lambda t: False).words, {})
            t = Talk(root, plan[n].get(0), when, relay=relay, until=600, seed=1000 * n)
            self.finish.append(t.out["finish"])
            self.made.append(t.w.made)
            self.locked.append(t.core.locked)
            self.did.append(t.did)
            for x in (between or {}).get(n, ()):
                relay.say(x)
        self.told, self.r = relay.told, relay


def again(root):
    """重来、复位那会儿说的话：停、取消不报错、不带进下一轮，回一句；别的话留给下一轮。票号接着往上加，旧票不认。退出以前没轮到的，逐句回一声。"""
    bad = []
    ok = say(bad)
    r = Rounds(root, {1: {0: "备餐", 40: "重来"}, 2: {40: ("盘子", 1), 60: ("盘子", 2), 300: "退出"}}, between={1: ["备餐"]})
    ok(r.finish == ["重来", "退出"] and r.did == [[(0, pd.SKILL)], [(0, pd.SKILL), (60, "盘子")]] and r.r._no == 2 and [t["text"] for t in r.told if t["kind"] == "stale"] == ["旧答复，不用了：盘子"], f"重来以后的旧票：{r.did}，{[t['text'] for t in r.told]}")
    r = Rounds(root, {1: {0: "备餐", 40: "重来"}, 2: {80: "退出"}}, between={1: ["打开上层抽屉", "停", "取消", "备餐"]})
    ok(r.did[1] == [(0, pd.SKILL)] and [t["kind"] for t in r.told if t["round"] == 1][-4:] == ["bye", "void", "nothing", "nothing"], f"复位那会儿说的停、取消：{r.did}，{[(t['round'], t['kind']) for t in r.told]}")
    t = Talk(root, "备餐", {10: ["打开上层抽屉", "退出", "备餐"], 11: ["柜顶"]}, until=60)
    ok(t.out["finish"] == "退出" and t.out["steps"] == 11 and t.back("柜顶") == ["void"] and t.back("备餐", 1) == ["void"], f"退出以前没轮到的：{t.kinds}，{t.out['steps']}")
    fresh = eb.Timed(rg.assemble(kit_of(Play()), Play(), root, lambda t: False).words, {})
    fresh.say("停")                                                 # 一轮都还没开始
    t = Talk(root, "备餐", until=40, relay=fresh)
    ok(t.told[0]["kind"] == "nothing" and t.mid.mode == "run" and t.said("放到哪儿？") == [ASK], f"还没开始就说停：{t.kinds}")
    return bad


def wont_start(root):
    """装的时候查：两个开关、三个去向，每样少一次；地方名和整句同名、地方填成别的指令、卡片坏了、口令对不上：都不启动，说清是哪一样。都对就启动。"""
    bad, w = [], Play()
    go = lambda d=root, flow=ENTRY, kit=None: rg.assemble(kit or kit_of(w), w, d, lambda t: False, flow=flow)
    go()
    L = ENTRY["lift_off"]
    flows = {"没有打开": [{**ENTRY, "guard": False}, {**ENTRY, "lift_off": None}, {**ENTRY, "lift_off": replace(L, always=False)}, {"lift_off": L}, dict(FLOW)], "缺：炉子": [{**ENTRY, "lift_off": replace(L, after=L.after - {STOVE_AT})}], "缺：柜顶": [{**ENTRY, "lift_off": replace(L, after=L.after - {TOP})}], "缺：盘子": [{**ENTRY, "lift_off": replace(L, after=L.after - {PLATE})}]}

    def refused(what, text, **kw):
        try:
            go(**kw)
            bad.append(f"{what}：照样启动了")
        except rg.WontStart as e:
            if text not in str(e):
                bad.append(f"{what}：说的是“{e}”，没有“{text}”")
        except Exception as e:
            bad.append(f"{what}：没有说清楚就 {type(e).__name__}")
    for text, xs in flows.items():
        for x in xs:
            refused(str(x)[:60], text, flow=x)
    card = lambda options, name=pd.SKILL: slot_form(name, (PICK, "拿起碗"), (pd.QUESTION, options), "放到你说的地方", [(FIRE, "打开炉子")], (STOVE_AT, "放到炉子"), version=2)
    for what, form, text in (("地方名和整句同名", card({PLATE: PLATE, "柜顶": TOP}), "和整句同名"), ("地方填成打开炉子", card({"盘子": DRAWER, "柜顶": TOP}), "不是放到哪儿"), ("另一张卡片填错了", card({"盘子": DRAWER, "柜顶": TOP}, "rule-9"), "rule-9")):
        with tempfile.TemporaryDirectory() as d:
            rg.teach(d)
            CardStore(Path(d) / rg.CARDS).save(form)
            refused(what, text, d=d)
    with tempfile.TemporaryDirectory() as d:
        rg.teach(d)
        (Path(d) / rg.CARDS / "rule-2.json").write_text("{坏的")
        refused("卡片坏了", "用不了", d=d)
        (Path(d) / rg.CARDS / "rule-2.json").unlink()
        refused("没有这张卡片", "用不了", d=d)
        rg.teach(d)
        (Path(d) / rg.UPPER).write_text(json.dumps({"format": 1, "phrases": {"开饭": {"skill": "rule-2"}}}))
        refused("口令对不上", "口令和词表对不上", d=d)
    kit = kit_of(w)
    kit.goals.pop(DRAWER)
    refused("中间层不会做词表里的一句", "不会做", kit=kit)
    old = Path(rg.__file__).resolve().parents[3] / "runs/gen2_stopgo_fix3/flow/system"
    if old.exists():                                                # 现造的和以前教的一样
        same = all((Path(root) / x).read_bytes() == (old / x).read_bytes() for x in ("upper.json", "cards/rule-2.json"))
        say(bad)(same, "现造的口令和卡片，和以前的不一样")
    return bad


def shouting(root, n=160):
    """别的线程一边说话一边按停：不报错，一句不丢，一句不重，每句都有回话；下达的次数和接了的句数一样；最后停得住。"""
    bad = []
    for seed in range(3):
        g, words = np.random.default_rng([20261231, seed]), ["停", "取消", "继续", "备餐", "盘子", "放到柜顶", "打开上层抽屉", "只放到炉子", "换成盘子", "开饭", "拿起碗"]
        said, stop = [], threading.Event()

        def shout(r, g=g, said=said, stop=stop):
            for i in range(n):
                x = words[int(g.integers(len(words)))] if i % 5 else "停" if i % 2 else "取消"
                said.append((r.say(x), x))
                time.sleep(float(g.random()) * 0.002)
            stop.set()
        w = Play()
        relay = eb.Timed(rg.assemble(kit_of(w), w, root, lambda t: False).words, {})
        th = threading.Thread(target=shout, args=(relay,))
        end = [("停", 5), ("退出", 30)]                             # 说完、处理完以后，再过几步说
        since = {"k": None}

        def on_step(k, t, relay=relay, th=th, stop=stop, end=end, since=since):
            time.sleep(0.0001)                                      # 让别的线程轮得上
            if k == 1:
                th.start()
            if since["k"] is None and stop.is_set() and not relay._line and not relay._pend:
                since["k"] = k
            if end and since["k"] is not None and k >= since["k"] + end[0][1]:
                relay.say(end.pop(0)[0])
        t = Talk(root, "备餐", relay=relay, until=100000, on_step=on_step)
        th.join()
        ok = say(bad, f"第 {seed} 遍：")
        ok([h["text"] for h in relay.heard][1:-2] == [x for _, x in said] and [i for i, _ in said] == list(range(1, n + 1)), "听到的次序乱了，或者丢了")
        lone = [h["text"] for h in relay.heard if not any(x["word"] == h["i"] for x in relay.told)]
        ok(not lone, f"没有回话的：{lone[:5]}")
        gone = sum(e["kind"] in ("refused", "handback") and any(e["step"] == s for s, _ in t.did) for e in t.out["events"] if e["kind"] != "refused" or e["info"].get("asked") in (None, "instruct"))
        took = t.kinds.count("ok") + sum(x["text"] == "刚说的那句也取消了" for x in t.told)
        ok(took == len(t.did) - gone, f"下达 {len(t.did)}，没接 {gone}，说接了的 {took}")
        ok(t.out["finish"] == "退出" and t.mid.mode == "paused" and not t.live and not t.w.fell, f"最后 {t.out['finish']}，{t.mid.mode}，停着时有票 {t.live[:3]}，摔 {t.w.fell[:3]}")
    return bad


# ======================================================================
# 重放、插话、打字：假场景里从头走，核对查不查得出
# ======================================================================
def fake_pair(t):
    """清单里的一项 → (假的旧记录, 时刻表, 造同样场景的函数)。"""
    k, e = t["target"], t["episode"]
    if t["batch"] in ("swap", "card"):
        card = t["way"] == "on_card"
        q = dict(base.task_of(card=card, target=k, then=[FIRE]), episode=e, seed=97000 + e, tail=20, card=card, **({"to": sg_next(k, e), "at": 10, "hold": 20} if t["batch"] == "swap" else {}))
        make = lambda: base.World(base.Script(grip=lambda t: 1.0 if 15 <= t < 160 else -1.0, preds={**{y: base.late(150 + y) for y in SOURCES}, 8: base.late(330)}))
        w = make()
        kit = base.kit_of(w)
        with tempfile.TemporaryDirectory() as d:
            memory = (Path(d) / "upper.json", Path(d) / "cards") if card else None
            if card:
                rg.teach(d)
            log = fix.SynLog(w) if t["batch"] == "swap" else fix.OldLog(w)
            old = log.record(dict(q, **(sg.run_flow if t["batch"] == "swap" else pw.run_pickwait)(w, kit, q, None, log, memory, **FLOW)))
        return old, make
    arm = {"run": "A", "cut": "A", "stop": "C", "drop": "X"}[t["batch"]]
    x = dict(gd._chain(arm, k, e, gd.stops("chain")[gd.key(k, e)]))
    make = lambda: sy.chain_world(k, e)
    return sy.play(x, world=make(), region=ad.LOW), make


def sg_next(k, e):
    from cerebel.evaluation.stopgo_design import NEXT
    return NEXT[NEXT[k]] if e % 2 else NEXT[k]


def fake_new(t, old, make, root, cut=None):
    """同样的假场景，走新入口的装配和传话 → 假的新记录。"""
    w = make()
    kit = base.kit_of(w)
    if t["batch"] not in ("swap", "card"):
        kit.policy, kit.regions = syn.Still(w, kit.cfg.n_action_steps), {**kit.regions, FIRE: ad.LOW}
    kit.goals.update({x: x for x in rg.OTHERS.values()})
    times, log = bd.times(old["meta"], cut), sy.ChainLog(w)
    r = eb.replay(w, kit, root, times, None, old["meta"]["seed"], log)
    if "memory" in old["meta"]:
        r["memory"] = old["meta"]["memory"]
    return log.record(dict(old["meta"].get("keep", {}), target=t["target"], episode=t["episode"], seed=old["meta"]["seed"], **r)), times


def usable(t, old):
    """假的旧记录能不能拿来比：真的清单里没有的几样不要。"""
    m = old["meta"]
    odd = m["finish"] in ("max_total_steps", "handback:unsure:last")      # 说放哪儿时不稳的：旧的整件交还，新的只拒
    odd |= any(e["kind"] == "handback" or e["kind"] == "paused" and e["info"]["phase"] == "none" for e in m.get("layer", ()))      # 停着时没拿稳的；都做完了才停的
    odd |= bool(m["lifts"]) and m["lifts"][0]["rise"] is None       # 抬手时取消的：放好的那句，旧的清单里没有，新的算做完
    return not odd and (t["batch"] != "run" or fine(old))


def fine(old):
    """假的旧记录里抬过手、退开了的：清单里挑的都是这样的。"""
    return bool(old["meta"]["lifts"]) and (old["meta"]["lifts"][0]["rise"] or 0) >= 0.05


def replays(root, n=8):
    """重放：假的旧记录，同样的假场景走新入口，除了写死的那几样都相同；五批都有，停在九段都有；插话的只多一次拒绝。"""
    bad, went = [], Counter()
    for batch in bd.GROUPS:
        T = bd.tasks(batch) + ([{"batch": batch, "way": "on", "target": k, "episode": e} for k in SOURCES for e in range(20, 34)] if batch == "stop" and n >= 8 else [])      # 假场景里真清单的那 30 个停不全九段，多补几个
        for t in T if n is None else [t for i, t in enumerate(T) if i % 10 < n // 3 + 1] if batch != "stop" else T[:: 1 if n >= 8 else 5]:
            old, make = fake_pair(t)
            if not usable(t, old):
                continue
            new, _ = fake_new(t, old, make, root)
            b = bs.same_check(new, old, batch)[2]
            bad += [f"{batch} {t['way']} {t['target']} 的 {t['episode']} 号：{x}" for x in b[:3]]
            went[batch] += 1
            went.update(e["info"]["phase"] for e in old["meta"].get("layer", ()) if e["kind"] == "paused" and batch == "stop")
            if batch == "run" and not b:
                f, nth = old["meta"]["f"], went["cut"]
                new2, times = fake_new(t, old, make, root, cut=(nth, f))
                step = f + bd.CUT_WAIT if nth % 2 == 0 else next(c["step"] for c in old["meta"]["commands"] if c["step"]) + bd.CUT_PLACE
                word = times["when"][step]
                b = bs.cut_check(new2, new, (step, word, rg.SAY[word]))[2]
                bad += [f"插话 {t['target']} 的 {t['episode']} 号（{word}）：{x}" for x in b[:3]]
                went["cut"] += 1
    if n >= 8:
        lack = [x for x in (*bd.GROUPS, "cut", "act", "wait", "rest", "lift", "reposition") if not went[x]]
        bad += [f"没走到 {lack}"] if lack else []
    return bad


FLOPS = {1: {"never": (PLATE,)}, 3: {"never": (STOVE_AT,)}, 5: {"never": (PLATE,)}}      # 第几次走的假场景里，哪儿放不成：三轮都是头一次没做成、第二次走完


def typing(root):
    """照剧本打字的人（和正式走一遍是同一份剧本、同一个人），假场景里从头走。都做得成：三轮一次走完。每轮头一次没做成：说重来，第二次走完，没走完的也核。三次都没走完、90 秒什么都没等到：说退出，算没过。开抽屉没做成，本来就算走到。"""
    bad = []
    S, R, h = fake_session(root)
    rows, tries, b = bs.typed_check(S, R)
    say(bad, "都做得成：")(not b and [x[:3] for x in tries] == [(1, 1, True), (2, 1, True), (3, 1, True)] and len(rows) == 28 and h.over and not h.lost, f"{b[:3]}，{tries}")
    S, R, h = fake_session(root, FLOPS)
    rows, tries, b = bs.typed_check(S, R)
    ok = say(bad, "每轮头一次没做成：")
    ok(not b and [x[:3] for x in tries] == [(p, n, n == 2) for p in (1, 2, 3) for n in (1, 2)] and all("没做成" in x[3] for x in tries if not x[2]) and h.log == [(a, c, d, e) for a, c, d, e in tries], f"{b[:3]}，{tries}，{h.log}")
    ok([[x["text"] for x in s["heard"]][-1] for s in S] == ["重来"] * 5 + ["退出"] and [s["seed"] for s in S] == [1000 * i for i in range(6)] and [x["word"] for x in rows if x["part"] == 1 and x["try"] == 1] == ["开饭", "备餐", "放到柜顶", "停", "换成盘子", "重来"], f"说的话 {[[x['text'] for x in s['heard']] for s in S]}")
    S, R, h = fake_session(root, {n: {"never": (PLATE,)} for n in range(1, 9)})
    ok = say(bad, "三次都没走完：")
    ok(h.lost and h.over and len(S) == 3 and [s["finish"] for s in S] == ["重来", "重来", "退出"] and [x[:3] for x in h.log] == [(1, 1, False), (1, 2, False), (1, 3, False)] and bs.typed_check(S, R)[2], f"{h.log}，{[s['finish'] for s in S]}，{bs.typed_check(S, R)[2][:2]}")
    S, R, h = fake_session(root, deaf="手也退开了")                 # 该听到的那句没有出现，也没有没做成
    ok = say(bad, "90 秒什么都没等到：")
    ok(not h.over and len(S) == 1 and S[0]["finish"] == "退出" and S[0]["heard"][-1]["text"] == "退出" and bs.typed_check(S, R)[2] and S[0]["steps"] / 20 - S[0]["heard"][-2]["step"] / 20 > 90, f"{[s['finish'] for s in S]}，{[x['text'] for s in S for x in s['heard']]}")
    S, R, h = fake_session(root, {1: {"pick": 18}})
    rows, tries, b = bs.typed_check(S, R)
    say(bad, "没拿起来：")(not b and tries[0][:3] == (1, 1, False) and "没拿起来" in tries[0][3] and [x["word"] for x in rows][:3] == ["开饭", "备餐", "重来"], f"{b[:3]}，{tries}")
    S, R, h = fake_session(root, {1: {"never": (DRAWER,)}})
    rows, tries, b = bs.typed_check(S, R)
    say(bad, "开抽屉没做成：")(not b and [x[:3] for x in tries] == [(1, 1, True), (2, 1, True), (3, 1, True)], f"本来就算走到：{b[:3]}，{tries}")
    return bad


def overtime(root):
    """放超时以后再说放哪儿：没张过爪、碗还拿稳着的，接，只做这一句；张过爪的、没拿稳的，不接。回话把这条路说清楚。别的活超时，说可以说别的。"""
    bad, text = [], "超时，没做成：放到柜顶。碗还拿稳着的话，可以再说一次放到哪儿；不然就取消，或者重来"
    short = lambda rig: setattr(rig.core, "limits", {"pick": 300, "place": 60, "other": 60})
    for name, kw, want, why in (("没张过爪，还拿稳", {"place": (999, 999)}, "ok", ""), ("张过爪", {"place": (12, 999)}, "no", "手可能还在碗里"), ("没张过爪，这一步不稳", {"place": (999, 999), "shaky": (105,)}, "no", "还没拿稳")):
        w = Play(**kw)

        def on_step(k, t, w=w):
            if k == 100:
                w.place = (12, 15)                                  # 再说一次，这回放得成
        t = Talk(root, "备餐", {33: ["柜顶"], 101: ["盘子"], 105: ["放到盘子"]}, until=330, world=w, edit=short, on_step=on_step)
        ok = say(bad, f"放超时，{name}：")
        ok(t.said(text) == [93] and t.back("盘子") == ["whole"] and t.back("放到盘子") == [want] and (want == "ok" or t.said(why) == [105]), f"{[(x['step'], x['text']) for x in t.told][-5:]}")
        ok(t.w.made == ([PLATE] if want == "ok" else []) and not t.w.fell and not t.core.locked, f"做成 {t.w.made}")
    t = Talk(root, "备餐", {33: ["柜顶"], 260: ["打开上层抽屉"]}, until=330, never=(FIRE,), edit=short)
    say(bad)(len(t.said("超时，没做成：打开炉子。可以说别的")) == 1 and t.made(TOP, DRAWER) and t.r._s == State(), f"开炉子超时，再说别的：{[x['text'] for x in t.told][-4:]}，{t.w.made}")
    return bad


def interrupting(root):
    """Ctrl+C：第一次当作说了"退出"，这一轮照常结束、存得下来；正在复位的时候按，下一轮一开始就退出；再按一次才硬断。"""
    bad, was = [], signal.getsignal(signal.SIGINT)
    ok = say(bad)
    words = rg.assemble(kit_of(Play()), Play(), root, lambda t: False).words
    try:
        r = eb.Timed(words, {})
        signal.signal(signal.SIGINT, rg.quit_first(r))
        t = Talk(root, "备餐", {41: ["盘子"]}, relay=r, until=200, on_step=lambda k, t: os.kill(os.getpid(), signal.SIGINT) if k == 40 else None)
        ok(t.out["finish"] == "退出" and t.out["steps"] == 41 and [h["text"] for h in r.heard] == ["备餐", "退出", "盘子"] and t.back("盘子") == ["void"], f"按一次：{t.out['finish']}，{t.out['steps']}，{t.kinds}")
        hard = False
        try:
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.01)
        except KeyboardInterrupt:
            hard = True
        ok(hard, "再按一次，没有硬断")
        r = eb.Timed(words, {})
        signal.signal(signal.SIGINT, rg.quit_first(r))
        os.kill(os.getpid(), signal.SIGINT)                         # 还没开始（正在复位）
        time.sleep(0.01)
        t = Talk(root, None, relay=r, until=50)
        ok(t.out["finish"] == "退出" and t.out["steps"] == 0, f"正在复位的时候按：{t.out['finish']}，{t.out['steps']} 步")
    except KeyboardInterrupt:
        bad.append("按一次就硬断了")
    finally:
        signal.signal(signal.SIGINT, was)
    return bad


def fake_session(root, worlds=None, deaf=None, human=None):
    """→ (每次一行, 每次逐步的, 打字的人)。人看到的就是脚本会打印的那些字。worlds：{第几次走: 假场景哪儿做不成}。deaf：有这几个字的那一行不给他看。"""
    human, session, rounds, relay, marks, n, total = human or es.Human(), [], [], None, (0, 0), 0, [0]
    clock = lambda: total[0] / 20                                   # 20 步/秒

    def see(line):
        if deaf is None or deaf not in line:
            human.see(clock(), line)
    while True:
        n += 1
        kw = dict((worlds or {}).get(n, {}))
        pick = kw.pop("pick", None)
        w = Play(**{"place": (60, 65), "need": 90, **kw})           # 放得慢一点，像真的：过 1 秒喊停的时候碗还在手里
        kit, seed = kit_of(w), 1000 * (n - 1)
        state = w.reset(seed=seed)
        rig = rg.assemble(kit, w, root, lambda t: w.check(kit.goals[t]))
        w.core = rig.core
        if pick is not None:
            rig.core.limits = {**rig.core.limits, "pick": pick}
        if relay is None:
            relay = Relay(rig.words, out=lambda r: see(r["text"]))
        steps = rg.Steps(rig, state)
        see(f"——第 {n} 轮。说吧——")

        def on_step(k, now):
            steps.add(now)
            total[0] += 1
            x = human.next(clock()) or (es.QUIT if human.stuck(clock()) and relay.heard[-1]["text"] != es.QUIT else None)
            if x is not None:
                time.sleep(0.0005)                                  # 真的时刻要分得出先后
                relay.say(x)
        r = rg.drive(rig, relay, w, state, seed, on_step=on_step, max_steps=5000)
        (i, j), marks = marks, relay.so_far()
        session.append(json.loads(json.dumps({"round": n, "seed": seed, "heard": relay.heard[i: marks[0]], "told": relay.told[j: marks[1]], **{k: r[k] for k in ("commands", "events", "layer", "steps", "finish")}})))
        rounds.append({k: np.array(v) for k, v in steps.rows.items()})
        if r["finish"] != "重来":
            return session, rounds, human


def spoiled(root):
    """记录故意改坏一处：重放的、插话的、打字的，核对每一种都查得出。"""
    bad, tiny = [], lambda v: np.nextafter(v, np.inf)
    T = {b: bd.tasks(b) for b in bd.GROUPS}
    lift = next((x for t in T["stop"] for x in [(t, *fake_pair(t))] if any(e["kind"] == "paused" and e["info"]["phase"] == "lift" for e in x[1]["meta"]["layer"]) and fine(x[1])), None)
    if lift is None:
        return ["假批次里没有抬手时停的"]
    card = next(x for t in T["card"] for x in [(t, *fake_pair(t))] if fine(x[1]))
    for t, old, make in (lift, card):
        new, _ = fake_new(t, old, make, root)
        if bs.same_check(new, old, t["batch"])[2]:
            return [f"没改坏的却报了 {bs.same_check(new, old, t['batch'])[2][:3]}"]
        s = next(e["step"] for e in new["meta"]["marks"] if e["kind"] == "ready")
        ev = lambda kind, **kw: lambda r: next(e for e in r["meta"]["events"] if e["kind"] == kind).update(kw)
        faults = {"命令差一位": lambda r: r["action_cmd"].__setitem__((30, 0), tiny(r["action_cmd"][30, 0])), "状态差一位": lambda r: r["state_obj_pos"].__setitem__((40, 1, 2), 1e-12), "少一步": lambda r: r.update({k: v[:-1] for k, v in r.items() if isinstance(v, np.ndarray) and len(v) in (len(r["stage"]), len(r["stage"]) + 1)}), "stage 别处也不同": lambda r: r["stage"].__setitem__(s - 5, 0),
                  "stage 该不同的没不同": lambda r: r["stage"].__setitem__(s + 3, 2), "随机流": lambda r: r["meta"]["samples"][-1].update(noise="x"), "采样前的历史": lambda r: r["meta"]["samples"][2].update(hist="x"), "抬了几厘米": lambda r: r["meta"]["lifts"][0].update(rise=0.07), "多报一次退开了": lambda r: r["meta"]["events"].append(next(e for e in r["meta"]["events"] if e["kind"] == "clear")),
                  "没报退开了": lambda r: r["meta"].update(events=[e for e in r["meta"]["events"] if e["kind"] != "clear"]), "起始区域查早了": lambda r: r["meta"]["start_checks"][0].update(step=s), "报的事": ev("clear", instruction="x"), "有一句没有回话": lambda r: r["meta"].update(told=[x for x in r["meta"]["told"] if x["word"] != 1]), "回了一句听不懂": lambda r: r["meta"]["told"].append({"kind": "unknown", "text": "x", "word": 0, "step": 1}),
                  "多下达一次": lambda r: r["meta"]["commands"].append({"step": 9, "kind": "instruct", "instruction": PICK}), "多问一次": lambda r: r["meta"]["told"].append({"kind": "ask", "text": "x", "word": None, "step": 1}), "抓到的步": lambda r: r["meta"].update(f=1), "限幅的统计": lambda r: r["meta"].update(control={})}
        faults |= {"抬手时停的说成开炉子": lambda r: next(e for e in r["meta"]["layer"] if e["kind"] == "paused").update(text=FIRE), "锁": lambda r: r["meta"].update(lock={"why": "x"}), "手的状态": lambda r: r["hand"].__setitem__(9, 3)} if t["batch"] == "stop" else {"卡片的日志": lambda r: r["meta"]["card_log"].pop(), "口令和卡片的内容": lambda r: r["meta"]["memory"].update(upper="x"), "下给中间层的话": lambda r: r["meta"]["issued"].pop()}
        for name, f in faults.items():
            r = copy.deepcopy(new)
            f(r)
            bad += [] if sy.caught_by(lambda r=r: bs.same_check(r, old, t["batch"])[2]) else [f"重放（{t['batch']}）改坏（{name}），没有查出来"]
    # 插话
    t, old, make = next(x for t in T["run"] for x in [(t, *fake_pair(t))] if fine(x[1]))
    a, _ = fake_new(t, old, make, root)
    b, times = fake_new(t, old, make, root, cut=(0, old["meta"]["f"]))
    at = old["meta"]["f"] + bd.CUT_WAIT
    c = lambda r: bs.cut_check(r, a, (at, "打开炉子", FIRE))[2]
    bad += [f"插话，没改坏的却报了 {c(b)[:3]}"] if c(b) else []
    for name, f in {"命令差一位": lambda r: r["action_cmd"].__setitem__((at + 1, 0), 1e-300), "stage": lambda r: r["stage"].__setitem__(5, 1), "多拒一次": lambda r: r["meta"]["events"].insert(3, next(e for e in r["meta"]["events"] if e["kind"] == "refused")), "没有拒": lambda r: r["meta"].update(events=[e for e in r["meta"]["events"] if e["kind"] != "refused"]), "拒的理由": lambda r: next(e for e in r["meta"]["events"] if e["kind"] == "refused")["info"].update(why="paused"),
                    "随机流": lambda r: r["meta"]["samples"][-1].update(noise="x"), "回成接了": lambda r: next(x for x in r["meta"]["told"] if x["kind"] == "no").update(kind="ok"), "又问了一遍": lambda r: r["meta"]["told"].append({"step": 1, "kind": "ask", "text": "x", "word": None})}.items():
        r = copy.deepcopy(b)
        f(r)
        bad += [] if sy.caught_by(lambda r=r: c(r)) else [f"插话改坏（{name}），没有查出来"]
    # 打字
    S, R, _ = fake_session(root)
    go = lambda s, r: bs.typed_check(s, r)[2]
    stop = next(h["step"] for h in S[0]["heard"] if h["text"] == "停")
    for name, f in {"丢了一句": lambda s, r: s[0]["heard"].pop(3), "两句换了次序": lambda s, r: s[0]["heard"].reverse(), "有一句没有回话": lambda s, r: s[1].update(told=[x for x in s[1]["told"] if x["kind"] != "early"]), "回的意思不对": lambda s, r: next(x for x in s[0]["told"] if x["kind"] == "hint").update(text="没有停着的活"), "停晚了两步": lambda s, r: next(e for e in s[0]["events"] if e["kind"] == "paused").update(step=stop + 2),
                    "停着时动了": lambda s, r: r[0]["cmd"].__setitem__((stop + 5, 0), 0.1), "停着时爪子动了": lambda s, r: r[0]["cmd"].__setitem__((stop + 5, 6), -1.0), "停着时记成没停": lambda s, r: r[0]["mode"].__setitem__(stop + 5, "run"), "一句做了两遍": lambda s, r: s[2]["commands"].append({"step": 3, "kind": "instruct", "instruction": PICK}), "少一轮": lambda s, r: (s.pop(), r.pop()), "种子没有加": lambda s, r: s[1].update(seed=0), "最后不是说退出": lambda s, r: s[2].update(finish="idle"),
                    "没有重新问": lambda s, r: s[1].update(told=[x for i, x in enumerate(s[1]["told"]) if not (x["kind"] == "ask" and any(y["kind"] == "ask" for y in s[1]["told"][:i]))])}.items():
        s, r = copy.deepcopy(S), copy.deepcopy(R)
        f(s, r)
        bad += [] if sy.caught_by(lambda s=s, r=r: go(s, r)) else [f"打字改坏（{name}），没有查出来"]
    # 有没走完的几次
    S, R, _ = fake_session(root, FLOPS)
    stop = next(h["step"] for h in S[0]["heard"] if h["text"] == "停")
    fail = lambda s: next(t for t in s["told"] if t["kind"] == "handback")
    bad += [f"有没走完的，没改坏的却报了 {go(S, R)[:3]}"] if go(S, R) else []
    for name, f in {"没走完的那次，没做成说成别的": lambda s, r: fail(s[0]).update(text="放好了"), "没走完的那次，停着时动了": lambda s, r: r[0]["cmd"].__setitem__((stop + 5, 0), 0.1), "没走完的那次，丢了一句": lambda s, r: s[2]["heard"].pop(1), "没走完的那次，有一句没有回话": lambda s, r: s[2].update(told=[t for t in s[2]["told"] if t["kind"] != "early"]), "没有没做成就重来": lambda s, r: s[4]["told"].remove(fail(s[4])),
                    "少留了没走完的一次": lambda s, r: (s.pop(2), r.pop(2)), "走完的那次没有了": lambda s, r: (s.pop(1), r.pop(1)), "重来以后不是从头打": lambda s, r: s[1]["heard"].pop(0), "没走完的那次，接都没接": lambda s, r: s[0].update(told=[t for t in s[0]["told"] if t["kind"] != "sent"])}.items():
        s, r = copy.deepcopy(S), copy.deepcopy(R)
        f(s, r)
        bad += [] if sy.caught_by(lambda s=s, r=r: go(s, r)) else [f"打字改坏（{name}），没有查出来"]
    return bad


# ======================================================================
# 按在一步算到一半的时候：读字的线程随时会按，这一步的消息（拿稳了、放好了、接着做了）可能还在后面
# ======================================================================
WHERE, LATER, GONE = "放到哪儿？（炉子、柜顶、盘子）", "拿稳了。继续以后再问放到哪儿", "刚说的那句也取消了"
WAYS = {"备餐": ("备餐", {36: ["柜顶"]}), "明说拿起碗": ("拿起碗", {35: ["放到炉子"], 150: ["打开上层抽屉"]}), "先停过再继续": ("备餐", {12: ["停"], 37: ["继续"], 72: ["盘子"]}), "换过地方": ("备餐", {33: ["炉子"], 39: ["停"], 63: ["换成柜顶"]}), "换成拿起碗": ("打开上层抽屉", {7: ["停"], 31: ["换成拿起碗"], 80: ["放到盘子"]})}
EARLY, EARLY_AT = "没问就先说盘子", 11                               # 第六条：先按后按本来就会走得不同，只查直接断言
# 按完再说的话：(紧跟着排进去的, {按完第几步: 说什么})。None = 拿最新的那张票答"盘子"
ASKING = {"取消": {"单说盘子、旧票、继续": ((), {3: ["盘子"], 8: [("盘子", 1)], 24: ["盘子"], 30: ["继续"], 36: ["柜顶"]}), "查稳以后说放到盘子": ((), {23: ["放到盘子"]}), "紧跟着说备餐": (("备餐",), {}), "紧跟着说放到盘子": (("放到盘子",), {})},
          "停": {"继续，拿新票答": ((), {5: ["盘子"], 25: ["继续"], 45: None}), "换成盘子": ((), {25: ["换成盘子"]})}}


def received(t):
    """报过的事，另加 got：传话那边在第几步收到。停、继续、取消是在两步之间办的，下一步才报。"""
    return [dict(e, got=e["step"] + (e["kind"] in ("paused", "unpaused") or e["kind"] == "cancelled" and not e["info"]["secure"])) for e in t.out["events"]]


class Mid(Talk):
    """走到第 k 步按 word。how = half：在那一步的 env_step 里面、observe 以前按；late：那一步结清以后按。k 以后原来排的话都不说了，只说 then。"""

    def __init__(self, root, way, k, word, how, more=(), then=None, until=70):
        first, when = WAYS[way] if way in WAYS else ("备餐", {EARLY_AT: ["盘子"]})
        when = {t: x for t, x in when.items() if t < k} | {k + d: x for d, x in (then or {}).items() if x is not None}
        self.issued, self.seen, self.k = [], [], k                  # 发过的票：(第几步, 票)；每步结清以后的样子：(第几步, 状态)
        w = Play()
        r = eb.Timed(rg.assemble(kit_of(w), w, root, lambda t: False).words, {}, on_ask=lambda n, where: self.issued.append((r._step, n)))
        fresh = next((d for d, x in (then or {}).items() if x is None), None)

        def look(i, t):
            self.seen.append((i, r._s))
            if fresh is not None and i == k + fresh - 1 and self.issued:      # 下一步轮到它
                r.answer("盘子", self.issued[-1][1])
        super().__init__(root, first, when, relay=r, until=k + until, on_step=look, **{how: {k: [word, *more]}})
        self.events = received(self)

    def after(self, kind):
        """按下以后收到的这一种事。"""
        return [e for e in self.events if e["kind"] == kind and e["got"] > self.k]

    def at(self, *kinds):
        """正好在按的那一步收到的。"""
        return [e for e in self.events if e["kind"] in kinds and e["got"] == self.k]


def unlike(a, b, word):
    """两种按法（a 按在一半，b 按在结清以后），人听见的回话有没有不同的意思 → 多出来的 [(a 的, b 的)]。许不同的只有写死的这几样，各自只在自己的情形里算数。"""
    k, cancel = a.k, word == "取消"
    x, y = (Counter(t["text"] for t in r.told) for r in (a, b))
    x, y = x - y, y - x
    now = lambda r, text: text in {t["text"] for t in r.told if t["step"] == k}
    asked, switched, rules = b.at("ask", "picked"), [e["info"]["switched"] for e in b.at("unpaused") if e["info"]["switched"]], []
    if asked and now(b, WHERE):                                     # 撞上拿稳了：结清以后按的，当场问过一句
        rules += [([], [WHERE])] if cancel else [([LATER], [WHERE])] if now(a, LATER) else []
    gone = next((t["word"] for t in a.told if t["text"] == GONE), None)
    if cancel and gone is not None and any(c["step"] == k - 1 for c in a.out["commands"] if c["kind"] == "instruct"):      # 刚说出去的那句
        oks = [t["text"] for t in b.told if t["word"] == gone and t["kind"] == "ok" and t["step"] == k]
        rules += [([GONE], oks)] if len(oks) == 1 else []           # 另一侧：同一句，当步恰好回过一次"好"
    if cancel and b.at("done"):
        rules.append((["做完了：备餐"], ["备餐做完了"]))
    if cancel and switched and switched[0] in rg.PLACES:
        rules.append(([f"换成“放到{switched[0]}”了"], [f"换成放到{switched[0]}了，之后接着做备餐"]))
    for p, q in rules:
        p, q = Counter(p), Counter(q)
        if p <= x and q <= y:
            x, y = x - p, y - q
    return [(sorted(x.elements()), sorted(y.elements()))] if x or y else []


def half_way(root, way, k, word, ask):
    """一个时刻、一种按法、一串话：两种按法各走一遍，互相比；再各自直接断言。→ 问题。"""
    more, then = ASKING[word][ask]
    a, b = (Mid(root, way, k, word, how, more, then) for how in ("half", "late"))
    bad = []
    ok = say(bad, f"{way}，第 {k} 步{word}，{ask}：")
    ok(a.cmds.tobytes() == b.cmds.tobytes() and a.out["commands"] == b.out["commands"], f"两种按法，命令或者动作不同：{a.did}，{b.did}")
    diff = unlike(a, b, word)
    ok(not diff, f"两种按法，回话的意思不同：{diff}")
    for name, t in (("按在一半", a), ("按在结清以后", b)):
        ok = say(bad, f"{way}，第 {k} 步{word}（{name}），{ask}：")
        new = [n for s, n in t.issued if s > k or s == k and t is a]      # 按下以后才发的票
        if word == "取消":
            _cancelled(ok, t, ask, new, k)
        else:
            _stopped(ok, t, ask, new, k)
    return bad


def _cancelled(ok, t, ask, new, k):
    """取消以后：不再问、不记着，旧的唤不醒；新说的话一句不丢。"""
    first = next((e for e in t.after("cancelled") if e["got"] == k + 1), None)
    i = next(i for i, x in enumerate(t.told) if x["kind"] == "pressed" and x["text"] == "好，这就取消")
    asks = [(x["step"], x["text"]) for x in t.told[i:] if x["kind"] in ("ask", "ask_later")]      # 按下以后又问的
    ok(first is not None and (not asks or ask == "紧跟着说备餐" and asks[0][0] > k + ASK) and not [s for s, st in t.seen if s == k and (st.asked or st.ticket is not None or st.early)], f"取消以后还问，或者还记着在问：{asks}")
    if first is None:
        return
    hand, locked, back = first["info"]["hand"], first["info"]["locked"], t.back
    put = any(e["instruction"] == PLATE for e in t.after("done"))   # 真的放好了（碗本来就在盘子上的，假场景不会再记一次做成，所以看报没报）
    if ask == "单说盘子、旧票、继续":
        ok(back("盘子", -3) == back("盘子", -1) == back("柜顶", -1) == ["whole"] and back("盘子", -2) == ["stale"], f"单说地方名、旧票：{back('盘子', -3)}，{back('盘子', -2)}，{back('盘子', -1)}")
        ok(not new and all(st == State() for s, st in t.seen if s > k) and not [s for s, _ in t.did if s >= k] and t.still(k), f"取消以后又动了，或者又问了：票 {new}，下达 {t.did}，{next((x for x in t.seen if x[0] > k and x[1] != State()), '')}")
    elif ask == "查稳以后说放到盘子":
        lost = locked or t.after("handback")
        ok(not new and back("放到盘子", -1) == (["locked"] if lost else ["ok"]) and t.did[-1] == (k + 23, PLATE) and put != bool(lost) and not t.w.fell, f"手里 {hand}，锁 {locked}：回 {back('放到盘子', -1)}，做成 {t.w.made}")
    else:
        x, text = ("备餐", pd.SKILL) if ask == "紧跟着说备餐" else ("放到盘子", PLATE)
        ok(back(x, -1) == (["locked"] if locked else ["ok"] if hand == "empty" else ["no"]) and t.did[-1] == (k + 1, text), f"紧跟着说的{x}：手里 {hand}，锁 {locked}，回 {back(x, -1)}，下达 {t.did[-2:]}")
        took = hand == "empty" and not locked
        ok(bool(new) == (took and x == "备餐") and (not took or x == "放到盘子" and put or x == "备餐" and t.r._s.asked and t.r._s.card == "备餐" and t.r._s.ticket == new[-1]), f"紧跟着说的{x}没有做下去：票 {new}，{t.r._s}，做成 {t.w.made}")


def _stopped(ok, t, ask, new, k):
    """真的停：没有当成取消。拿稳了、还没答的，继续以后重新问，新票能用。"""
    was = [e["step"] for e in t.events if e["kind"] in ("ask", "picked") and e["step"] <= k]
    open_ = bool(was) and not any(was[-1] <= s <= k and i != pd.SKILL for s, i in t.did) and not any(e["info"]["switched"] for e in t.events if e["kind"] == "unpaused" and was[-1] <= e["got"] <= k)
    ok(not t.after("cancelled") and "cancelled" not in t.kinds and not t.live, f"当成取消了，或者停着时手里有票：{[x['text'] for x in t.told][-4:]}")
    if ask == "继续，拿新票答":
        ok(t.back("盘子", -2 if t.issued and t.r.heard[-1]["who"] == "慢上层" else -1) == ["no"], "停着的时候说盘子，应当不接")
    if ask == "继续，拿新票答" and open_:
        ok(len(new) == 1 and t.said(WHERE)[-1] == k + 26 and t.issued[-1][0] == k + 26 and t.did[-1][0] == k + 45 and t.back("盘子", -1) == ["ok"] and t.w.made[-1:] == [PLATE], f"继续以后没有重新问，或者新票不能用：票 {t.issued}，问在 {t.said(WHERE)}，{t.did}，做成 {t.w.made}")
    elif ask == "换成盘子" and open_:
        ok(not new and t.after("unpaused")[0]["info"]["switched"] is not None and t.w.made[-1:] == [PLATE], f"问着的时候停，换成盘子：{t.did}，做成 {t.w.made}")


def too_early(root, k, word):
    """第六条：备餐，还没问就先说"盘子"，再停或者取消。那句早答要是还没用上，不许自己再发出去；停过再继续要重新问。"""
    bad = []
    for how in ("half", "late"):
        t = Mid(root, EARLY, k, word, how, (), {25: ["继续"]})
        ok = say(bad, f"先说了盘子，第 {k} 步{word}（{'按在一半' if how == 'half' else '按在结清以后'}）：")
        used = any(i == "盘子" for s, i in t.did)
        ok(not [s for s, _ in t.did if s > k or s == k and how == "half"], f"那句早答自己又发出去了：{t.did}")
        ok(used == (k > ASK or k == ASK and how == "late") and (used or t.back("盘子") == ["early", "void"]), f"该作废的没有作废，或者该用的没有用：{t.back('盘子')}，{t.did}")
        asks = [s for s, _ in t.issued if s > k]
        ok(len(asks) == (word == "停" and not used) and (not asks or asks[0] >= k + 26 and t.r._s.asked), f"停过再继续，重新问了 {asks}")
        ok(word == "停" or not t.said(LATER) and t.r._s == State(), f"取消以后还记着：{t.r._s}")
    return bad


def ends(root, way):
    """这条路从头走完 → (报过的事, 最后一件在第几步)。"""
    t = Mid(root, way, 400, "停", "late", until=0)
    ev = [e for e in t.events if e["got"] < 400]
    return ev, max(e["got"] for e in ev)


def midstep(root, part=None, few=False):
    """六条路，每一步各按一次停、取消，按在一步算到一半的时候：和这一步结清以后按的比，命令、动作逐位相同，回话意思相同；取消以后不再问、不发票、不留着，单说地方名和旧票都没有动静；真的停照旧重问；紧跟着排的新话不丢。"""
    bad, todo = [], []
    for way, (_, when) in WAYS.items():
        ev, last = ends(root, way)
        at = lambda *kinds, ev=ev: [e["got"] for e in ev if e["kind"] in kinds]
        hot = {*at("ask", "picked"), *at("unpaused"), *(at("done") if way != "明说拿起碗" else ()), *(t + 1 for t in when)}      # 这几步最要紧，都得真的按到
        ks = [k for k in range(1, last + 8) if k not in when]
        if not hot <= set(ks) or not at("ask", "picked"):
            bad.append(f"{way}：有几步按不到 {sorted(hot - set(ks))}")
        todo += [(half_way, way, k, word, ask) for k in (sorted(hot & set(ks)) if few else ks) for word in ASKING for ask in ASKING[word]]
    todo += [(too_early, k, word) for k in ((20, ASK, ASK + 1) if few else range(EARLY_AT + 1, 60)) for word in ASKING]
    i, n = part or (0, 1)
    for f, *a in todo[i::n]:
        bad += f(root, *a)
    if i == 0:                                                      # 单独点名："换成拿起碗"刚生效就取消，动作可能一样，要查回话
        for how in ("half", "late"):
            t = Mid(root, "换成拿起碗", 32, "取消", how, (), {3: ["盘子"], 24: ["盘子"]})
            say(bad, f"换成拿起碗刚生效就取消（{how}）：")([e["info"]["switched"] for e in t.at("unpaused")] == [PICK] and t.back("盘子") == t.back("盘子", 1) == ["whole"] and not t.said("先记着") and not t.r._s.picking and t.said("换成“拿起碗”了") == [32], f"{[(x['step'], x['text']) for x in t.told]}")
    return bad


# ======================================================================
# 连着按：前一批刚被中间层处理、回音还没到，后一批就按下了（一次贴进好几行，或者以后由程序来说）
# ======================================================================
KEYS = tuple(p for n in (1, 2, 3) for p in product(("停", "取消"), repeat=n))      # 一批按什么：停、取消的任意 1～3 次，14 种
TAILS = ((), ("打开上层抽屉",), ("放到盘子",), ("盘子",), ("继续",), ("换成盘子",))      # 最后一批后面跟着说的
SPOTS = {"备餐": (3, 19, 28, 29, 33, 40, 49, 62, 125), "明说拿起碗": (28, 29, 37)}      # 头一批在第几步结清以后按
SPOTS3 = {"备餐": (3, 28, 33, 49)}                                  # 三批的
CLEAR = "取消了。做完的：没有；没做的：拿起碗、放到你说的地方、打开炉子"


class Burst(Talk):
    """plan：[(第几步, [话…]), …]，每批一项。头一批在那一步结清以后说；后面的，how = half：在那一步的 env_step 里面、observe 以前说；late：那一步结清以后说。头一批以后，原来排的话都不说了。"""

    def __init__(self, root, way, plan, how, until=45):
        first, when = WAYS[way]
        self.plan, self.issued, self.modes = plan, [], []           # 发过的票：(第几步, 票)，每发一张叫一次慢上层；每步结清以后停没停
        w = Play()
        r = eb.Timed(rg.assemble(kit_of(w), w, root, lambda t: False).words, {}, on_ask=lambda n, where: self.issued.append((r._step, n)))
        rest = dict(plan[1:])
        super().__init__(root, first, {t: x for t, x in when.items() if t <= plan[0][0]}, relay=r, until=plan[-1][0] + until, on_step=lambda k, t: self.modes.append(t.rig.mid.mode),
                         late={**dict(plan[:1]), **(rest if how == "late" else {})}, half=rest if how == "half" else {})
        self.events = received(self)

    def halts(self, step):
        """在第几步收到的"停住了""取消了"。查完手补报的不算。"""
        return [e for e in self.events if e["got"] == step and (e["kind"] == "paused" or e["kind"] == "cancelled" and not e["info"]["secure"])]


SAME = {"下达的命令": lambda t: t.out["commands"], "动作": lambda t: t.cmds.tobytes(), "停没停": lambda t: t.modes, "发的票、叫慢上层的次数": lambda t: (t.issued, t.r._no), "拒的": lambda t: [(x["step"], x["text"]) for x in t.told if x["kind"] in ("no", "whole", "stale", "locked", "hint")],
        "没有回话的": lambda t: [h["text"] for h in t.r.heard if not any(x["word"] == h["i"] for x in t.told)]}


def bursts(root, way, plan):
    """一串：后面的批次按在一半和按在结清以后，各走一遍，互相比；再各自直接断言。→ 问题。"""
    bad, runs = [], {name: Burst(root, way, plan, how) for name, how in (("按在一半", "half"), ("按在结清以后", "late"))}
    a, b = runs.values()
    tag = f"{way}，" + "；".join(f"第 {k} 步“{'、'.join(x)}”" for k, x in plan)
    for what, f in SAME.items():
        say(bad, f"{tag}：")(f(a) == f(b), f"两种按法，{what}不同" + ("" if what == "动作" else f"：{f(a)}，{f(b)}"))
    # 人听见的话也逐句相同（先后、步号不比）。只有一种不同：早就停着，取消撞上拿稳了，结清以后按的那边已经说过一句"继续以后再问"
    x, y = (Counter(t["text"] for t in r.told) for r in (a, b))
    hit = [k for k, x_ in plan[1:] if "取消" in x_ and any(e["got"] == k and e["kind"] in ("ask", "picked") for e in b.events)]
    may = Counter([LATER] if any(t["text"] == LATER and t["step"] in hit for t in b.told) else [])
    say(bad, f"{tag}：")(not x - y and y - x == may, f"两种按法，回话不同：{dict(x - y)}，{dict(y - x)}")
    for name, t in runs.items():
        _obeyed(say(bad, f"{tag}（{name}）："), t)
    return bad


def _obeyed(ok, t):
    """每一批都真的送到了，下一步就生效；停着的时候手里没有票；最后一批只有停的，一定停住，后面的普通话都不接，继续、换要停满才动；最后一批有取消的，不会变成停着。"""
    for k, x in t.plan:
        want = "cancelled" if "取消" in x else "paused"             # 同一批里取消算数
        ok([e["kind"] for e in t.halts(k + 1)] == [want], f"第 {k} 步按的，第 {k + 1} 步收到的是 {[e['kind'] for e in t.halts(k + 1)]}，应为 {want}")
    ok(not t.live and not [s for s, _ in t.issued if t.modes[s - 1] == "paused"], f"停着的时候手里有票：{t.live}，{t.issued}")
    ok(not SAME["没有回话的"](t), f"没有回话：{SAME['没有回话的'](t)}")
    (k, x), n = t.plan[-1], len(t.modes)
    after = t.modes[k:]                                             # 第 k + 1 步起
    if "取消" in x:
        ok("paused" not in after, "取消了，却停在暂停")
        return
    tail = [y for y in x if y != "停"]
    left = next((k + 1 + i for i, m in enumerate(after) if m != "paused"), None)      # 第几步不再停着
    since = next(s for s in range(k + 1, 0, -1) if t.modes[s - 2] != "paused" or s == 1)      # 从第几步停着的
    held = t.cmds[since - 1: (left or n + 1) - 1]
    ok(not np.abs(held[:, :6]).any() and (held[:, 6] >= 0).all(), "停着的时候手动了，或者张了爪")
    moves = {e["got"]: e["info"] for e in t.events if e["kind"] == "unpaused" and e["got"] > k}
    if tail and tail[0] in ("继续", "换成盘子"):
        work = not any("取消" in y for _, y in t.plan)
        if tail[0] == "继续":
            ok((left is not None) == work, f"{'手上有活' if work else '手上没有活'}，说继续，第 {left} 步动了")
        ok(left is None and not moves or left is not None and left - since >= 20 and moves.get(left, {}).get("steps", 0) >= 20, f"没有停满 20 步就动了：从第 {since} 步停，第 {left} 步动，{moves}")
        ok(left is not None or any(y["kind"] in ("hint", "locked", "no") and y["step"] >= since + 20 for y in t.told), "没有动，也没有说为什么")
    else:
        ok(left is None and not moves and not [d for d in t.did if d[0] > k], f"喊了停，没有停住：第 {left} 步动了，下达 {t.did}")
        ok(not tail or t.back(tail[0], -1) == ["no"] and t.said("在暂停", "no") == [k + 1], f"喊停以后说的“{''.join(tail)}”：回 {t.back(tail[0], -1) if tail else ''}")


def together(root, way, how):
    """"拿稳了"和"停住了"同一步送到，先来拿稳了：停着的时候一张票都不发，一次都不叫慢上层；继续以后恰好问一次，拿新票能答。停按在前一步算到一半、前一步结清以后。"""
    bad = []
    t = Mid(root, way, ASK - 1, "停", how, (), {25: ["继续"], 45: None})
    ok = say(bad, f"{way}，第 {ASK - 1} 步停（{how}），第 {ASK} 步拿稳了：")
    ok([e["kind"] for e in t.events if e["got"] == ASK] == ["ask" if way == "备餐" else "picked", "paused"], f"没有撞到：第 {ASK} 步收到 {[e['kind'] for e in t.events if e['got'] == ASK]}")
    ok(not t.live and not [x for x in t.issued if x[0] < ASK + 25] and t.said(LATER) == [ASK], f"停着的时候发了票：{t.issued}，手里有票的步 {t.live[:3]}")
    ok([s for s, _ in t.issued] == [ASK + 25] == t.said(WHERE) and t.r._no == 1 and t.did[-1][0] == ASK + 44 and t.back("盘子", -1) == ["ok"] and t.w.made == [PLATE], f"继续以后应当恰好问一次，拿新票能答：{t.issued}，问在 {t.said(WHERE)}，{t.did}，做成 {t.w.made}")
    return bad


def rechecked(root, k, d, how, keys, tail):
    """第 k 步取消（手里拿着碗），过 10 步补报"碗还拿得稳"；第 k + d 步又按停、取消：新按的不许被那句补报吞掉。"""
    bad = []
    t = Burst(root, "备餐", [(k, ["取消"]), (k + d, [*keys, *tail])], how, until=30)
    ok = say(bad, f"第 {k} 步取消，过 {d} 步按“{'、'.join((*keys, *tail))}”（{how}）：")
    sure = [e["got"] for e in t.events if e["kind"] == "cancelled" and e["info"]["secure"]]
    ok(sure == [k + 10] == t.said("碗还拿得稳"), f"补报在第 {sure} 步")
    _obeyed(ok, t)
    stop = "取消" not in keys
    ok(t.said("停住了" if stop else "早就取消了") == [k + d + 1] and (not tail or tail == ("打开上层抽屉",) or stop or t.back("放到盘子") == (["ok"] if d + 1 >= 10 else ["no"])), f"新按的没有算数，或者后面的话接得不对：{[(x['step'], x['text']) for x in t.told[-5:]]}")
    return bad


NAMED = (                                                           # 审出来的两个反例：(两批, 每步人听见的话, 下达的, 每步停没停)。第二批的第几步写 0：按在一半的时候，传话那边记的还是上一步
    ([(3, ["停", "取消"]), (4, ["停", "打开上层抽屉"])], [(1, "好，备餐：先拿起碗"), (3, "好，这就停"), (3, "好，这就取消"), (0, "好，这就停"), (4, CLEAR), (5, "停住了"), (5, f"不接“打开上层抽屉”：{rl.PAUSED_TEXT}")], [(0, pd.SKILL)], ["run"] * 3 + ["still"] + ["paused"] * 45),
    ([(3, ["取消"]), (4, ["停", "取消", "打开上层抽屉"])], [(1, "好，备餐：先拿起碗"), (3, "好，这就取消"), (0, "好，这就停"), (0, "好，这就取消"), (4, CLEAR), (5, "早就取消了"), (6, "好，打开上层抽屉"), (22, "到位了，开始：打开上层抽屉"), (46, "做完了：打开上层抽屉")], [(0, pd.SKILL), (5, DRAWER)], ["run"] * 3 + ["still"] + ["run"] * 45))


def named(root, i, how):
    """审出来的两个反例，单独点名：逐步查下达的命令、动作、人听见的话，和第几步才接新话。"""
    bad = []
    plan, heard, did, modes = NAMED[i]
    t = Burst(root, "备餐", plan, how)
    ok = say(bad, f"反例{'一二'[i]}（{how}）：")
    got, want = [(x["step"], x["text"]) for x in t.told], [(s or (3 if how == "half" else 4), x) for s, x in heard]
    ok(sorted(got) == sorted(want), f"人听见的 {got}，应为 {want}")
    ok(t.did == did and t.modes == modes, f"下达 {t.did}，停没停 {t.modes[:8]}")
    ok(t.still(3) if modes[-1] == "paused" else t.still(3, 5) and t.w.made == [DRAWER], f"停住以后手动了，或者接的那句没有做：{t.w.made}")
    return bad


def burst_jobs(few=False):
    """→ [(哪个检查, 参数…)]。few：每条规矩弄错的时候用，挑几种。"""
    two = [(bursts, way, [(k, list(a)), (k + g, [*b, *x])]) for way, ks in SPOTS.items() for k in ks for a in KEYS for g in (1, 2) for b in KEYS for x in TAILS]
    small = [p for p in KEYS if len(p) < 3]
    three = [(bursts, way, [(k, list(a)), (k + 1, list(b)), (k + 2, [*c, *x])]) for way, ks in SPOTS3.items() for k in ks for a in small for b in small for c in small for x in TAILS[:5]]
    hit = [(together, way, how) for way in ("备餐", "明说拿起碗") for how in ("half", "late")]
    sure = [(rechecked, k, d, how, keys, tail) for k in (33, 40) for d in range(1, 15) for how in ("half", "late") for keys in (("停",), ("取消",), ("取消", "停"), ("停", "停")) for tail in ((), ("打开上层抽屉",), ("放到盘子",))]
    if few:
        two, three, sure = two[::197], three[::107], sure[::13]
    return [*((named, i, how) for i in range(2) for how in ("half", "late")), *hit, *two, *three, *sure]


def burst(root, part=None, few=False):
    """两批、三批停和取消连着按，后面跟一句话或者不跟：按在一步算到一半和按在结清以后，命令、动作、停没停、票、拒的、回话都相同；每一批都真的送到；最后喊的是停就一定停住；拿稳了和停住了撞在同一步不发票；补报碗还拿得稳不吞新按的。"""
    i, n = part or (0, 1)
    return [x for f, *a in burst_jobs(few)[i::n] for x in f(root, *a)]


def leaving(root, part=None, few=False):
    """第一次 Ctrl+C 只立标志：哪一步、哪一处按都在 3 步以内退出，和打"退出"一样；前后排着什么话、谁一直喊停都拦不住；受理过的停、取消等到自己的回音；收了尾再说的当场回；逐行插、真发信号、两把锁互等，都不卡、不报错；连按两次硬断。（entry_b_quit）"""
    from cerebel.evaluation import entry_b_quit                     # 它要用这里的假场景，所以用到时才载入
    return entry_b_quit.check(root, part, few)


CHECKS = (("听得懂哪些话", hearing), ("答放哪儿", answering), ("两个地方名都对得上", twins), ("没问就先说", early), ("被拒等于没说过", refusing), ("票", tickets), ("停、取消、继续、换", stopping), ("停着的时候说", paused), ("手上没有活", nothing), ("锁住以后", locking), ("重来、退出", again), ("放超时以后", overtime), ("Ctrl+C", interrupting), ("不启动", wont_start), ("别的线程", shouting), ("重放和插话", replays), ("照剧本打字", typing), ("记录改坏", spoiled), ("按在一步算到一半的时候", midstep), ("连着按", burst), ("按 Ctrl+C", leaving))
PARTS = {"按在一步算到一半的时候": 28, "连着按": 84, "按 Ctrl+C": 42}                  # 太长的，拆成几份一起跑


# ======================================================================
# 每条规矩故意弄错一次
# ======================================================================
def _swap(cls, name, make):
    return lambda: mock.patch.object(cls, name, make(getattr(cls, name)))


def _then(f):
    """原来的做完再做 f(self, …)。"""
    def make(real):
        def new(self, *a, **k):
            out = real(self, *a, **k)
            f(self, *a)
            return out
        return new
    return make


def _queue_stop(real):
    """停、取消也排队。"""
    def press(self, i, kind):
        self._line.append((i, kind + "!", kind, None))
    return press


def _do_queued(real):
    def do(self, item):
        if item[1].endswith("!"):
            PRESS(self, item[0], item[2])
            return CONTINUE
        return real(self, item)
    return do


PRESS = Relay._press


def _keep_line(real):
    """停以前说的不作废。"""
    def void(self, words=True):
        return real(self, words=False)
    return void


def _silent_void(real):
    """作废了不回一声。"""
    def void(self, words=True):
        n = len(self.told)
        real(self, words)
        del self.told[n:]
    return void


def _no_wait(real):
    """说了停、取消，不等真的停下。"""
    def tick(self, step):
        keep, self._pend = self._pend, set()
        try:
            return real(self, step)
        finally:
            self._pend |= keep
    return tick


def _lost_wait(real):
    """收到 paused 就算取消也有回音了。"""
    def paused(self, ev, info):
        out = real(self, ev, info)
        self._pend.clear()                                          # 要在换成"还没处理的那几样"以后再清
        return out
    return paused


def _all_at_once(real):
    """一步处理完所有的话：后一句顶掉前一句。"""
    def tick(self, step):
        out = real(self, step)
        while self._line and not self._pend and self._open:
            self._used = -1
            x = self._do(self._line.popleft())
            out = x if x.kind != "continue" else out
        return out
    return tick


def _no_rollback(real):
    """被拒了不退回去。"""
    def refused(self, ev, info):
        self._snap = None
        return real(self, ev, info)
    return refused


def _only_asked(real):
    """只认带 asked 的拒绝。"""
    def refused(self, ev, info):
        if info.get("asked") is None:
            self._tell("no", "x", self._word)
            self._word = self._snap = None
            return None
        return real(self, ev, info)
    return refused


def _eager(real):
    """不等确定没被拒，当场就说后面还做不做。"""
    def send(self, i, state, cmd, note=None):
        self._tell("ok", note, i)
        out = real(self, i, state, cmd, note)
        self._word = None
        return out
    return send


def _ticket_on_arrival(real):
    """票在收到的那一刻验，轮到它时不再验。"""
    def answer(self, place, ticket):
        with self._key:
            if ticket is not None and ticket == self._s.ticket and place in self.words.places:
                i = self._hear_down(place, "慢上层")
                self._line.append((i, "place", place, None))
                return i
            return real(self, place, ticket)
    return answer


def _takes_none(real):
    """没带票的当成人说的。"""
    return lambda self, place, ticket: self.say(str(place)) if ticket is None else real(self, place, ticket)


def _slow_commands(real):
    """慢上层也能发命令。"""
    return lambda self, place, ticket: self.say(str(place)) if place not in self.words.places else real(self, place, ticket)


def _refused_swap_voids(real):
    def refused(self, ev, info):
        if info.get("asked") == "switch":
            self._s = replace(self._s, ticket=None)
        return real(self, ev, info)
    return refused


def _never_voids_ticket(real):
    """票不作废：发过的都认。"""
    def do(self, item):
        i, kind, x, ticket = item
        if ticket is not None and 0 < ticket <= self._no:
            self._s = replace(self._s, ticket=ticket, asked=True)
        return real(self, item)
    return do


def _asks_while_paused(real):
    """停着也发票。"""
    def ask(self):
        keep = self._paused, self._pend
        self._paused, self._pend = False, set()
        try:
            real(self)
        finally:
            self._paused, self._pend = keep
    return ask


def _no_reask(real):
    """停过再继续，不重新问。"""
    def unpaused(self, ev, info):
        with mock.patch.object(self, "_ask", lambda: None):
            return real(self, ev, info)
    return unpaused


def _resets_number(real):
    def start(self, task):
        self._no = 0
        return real(self, task)
    return start


def _remembers_while_paused(real):
    """停着、还没问的时候说地方，先记着。"""
    def do(self, item):
        if self._paused and self._s.picking and item[1] in ("place", "say", "only") and item[3] is None and (self.words.places.get(item[2]) or self.words.only.get(item[2]) or self.words.say.get(item[2])) in self.words.places.values():
            self._paused = False
            try:
                return real(self, item)
            finally:
                self._paused = True
        return real(self, item)
    return do


def _place_alone(real):
    """闲着单说地方名，当成放到那儿。"""
    def do(self, item):
        i, kind, x, ticket = item
        if kind == "place" and ticket is None and not self._s.asked and not self._s.picking and not self._paused:
            return real(self, (i, "say", f"放到{x}", None))
        return real(self, item)
    return do


def _as_whole(real):
    """问着时说"放到盘子"，照整句算，卡片没了。"""
    def do(self, item):
        with mock.patch.object(self, "words", replace(self.words, answers={})):
            return real(self, item)
    return do


def _only_continues(real):
    """"只放到盘子"也当成回答，卡片接着做。"""
    def do(self, item):
        i, kind, x, ticket = item
        return real(self, (i, "say", x[1:], ticket) if kind == "only" else item)
    return do


def _guesses(real):
    """对得上不止一个地方名也猜一个。"""
    def cards(store, phrases, atoms):
        out = real(store, phrases, atoms)
        for name in out:
            out[name] = {v: k for k, v in store.resolve_slots(name, atoms).options.items()}
        return out
    return cards


def _hints_always(real):
    """没停着的时候说继续，也叫人取消。"""
    def refused(self, ev, info):
        keep, self._paused = self._paused, self._paused or info.get("asked") == "unpause"
        try:
            return real(self, ev, info)
        finally:
            self._paused = keep
    return refused


def _hint_when_locked(real):
    def refused(self, ev, info):
        keep, self._locked = self._locked, False
        try:
            return real(self, ev, info)
        finally:
            self._locked = keep
    return refused


def _carries_over(real):
    """复位那会儿说的停，带进下一轮。"""
    def start(self, task):
        late = [h for h in self.heard if h["step"] is None and self.words.parse(h["text"])[0] == "stop" and h["round"] == self._round]
        out = real(self, task)
        if late:
            self.mid.pause()
        return out
    return start


def _press_when_closed(real):
    def press(self, i, kind):
        if not self._open and self.mid is None:
            self.mid.pause()
        return real(self, i, kind)
    return press


def _drops_line(real):
    """重来的时候，后面说的话丢了。"""
    def start(self, task):
        self._line.clear()
        return real(self, task)
    return start


def _early_keeps(real):
    """先记着的早答，下一次拿起还认。"""
    def tick(self, step):
        e = [h for h in self.heard if h["text"] == "盘子"]
        if self._s.picking and self._s.early is None and e and self._s.card and not self._paused and any(t["word"] == e[-1]["i"] and t["kind"] == "void" for t in self.told):
            self._s = replace(self._s, early=(e[-1]["i"], "place", "盘子"))
        return real(self, step)
    return tick


def _first_early(real):
    """先说了几次，算第一次。"""
    def do(self, item):
        was = self._s.early
        out = real(self, item)
        if was is not None and self._s.early is not None:
            self._s = replace(self._s, early=was)
        return out
    return do


def _placed_twice(real):
    """照卡片做，退开的时候没说放好了。"""
    def clear(self, ev, info):
        self._placed = True
        return real(self, ev, info)
    return clear


def _skip_check(name):
    return lambda: mock.patch.object(rg, name, lambda *a: {} if name == "check_cards" else None)


def _idle(real):
    """空着就结束：第一句听不懂就退出。"""
    return property(lambda self: Pausable.idle.fget(self))


def _deaf(real):
    """听到没做成，不当回事。"""
    def see(self, now, line):
        after = None if self.over else self.script[self.part][self.i][0]
        if any(x in line for x in es.FAILS) and not (isinstance(after, tuple) and any(x in line for x in after)):
            return None
        return real(self, now, line)
    return see


def _carries_on(real):
    """说了重来，不从头打，接着往下。"""
    def next_(self, now):
        i = self.i
        x = real(self, now)
        if x == es.AGAIN and self.i == 0 and self.n > 1:
            self.i = i
        return x
    return next_


def _records_ask(real):
    """取消还没有回音时送来的拿稳了，照样记成在问。"""
    def ask(self):
        if "cancel" not in self._pend:
            return real(self)
        self._s = replace(self._s, picking=False, asked=True, ticket=None)
        self._tell("ask_later", LATER)
    return ask


def _stop_is_cancel(real):
    """停还没有回音时送来的拿稳了，也不记。"""
    return lambda self: None if self._pend else real(self)


def _keeps_state(real):
    """收到"取消了"，不再清一次。"""
    def cancelled(self, ev, info):
        keep = self._s, self._snap
        out = real(self, ev, info)
        self._s, self._snap = keep
        return out
    return cancelled


def _clears_line(real):
    """收到"取消了"，把排着的新话也清掉。"""
    def cancelled(self, ev, info):
        self._line.clear()
        return real(self, ev, info)
    return cancelled


class Deaf:
    """按了也不往下送。"""
    step = 0
    pause = cancel = lambda self: None


def _press_once(real):
    """上一次按的还没有回音，就不再真的按。"""
    def press(self, i, kind):
        keep = self.mid
        if self._open and kind in self._pend:
            self.mid = Deaf()
        try:
            return real(self, i, kind)
        finally:
            self.mid = keep
    return press


def _cross_off(*kinds):
    """收到回音，自己一样样划掉，不去看中间层还有没有没处理的。"""
    def make(real):
        def got(self, ev, info):
            keep = set(self._pend)
            out = real(self, ev, info)
            if not info.get("secure"):
                self._pend = keep - set(kinds) - ({"stop"} if "pause" in info.get("voided", ()) else set())
            return out
        return got
    return make


def _asks_only():
    """不留记号，全靠现问中间层。"""
    return mock.patch.object(Relay, "_pend", property(lambda self: self.mid.pressed() if self._open and self.mid is not None else set(), lambda self, v: None), create=True)


def _blind_start(real):
    """新的一轮开始时不看标志，也不管登记过没有。"""
    def start(self, task):
        keep, self._away, self._bye = (self._away, self._bye), False, None
        try:
            return real(self, task)
        finally:
            self._away, self._bye = keep[0] or self._away, keep[1]
    return start


def _queues_up(real):
    """登记了就排队，和打的"退出"一样。"""
    def heed(self):
        if self._away and self._bye is None and not self._shut and not getattr(self, "queued", False):
            self.queued = True
            self._line.append((self._hear_down(rl.QUIT, "人"), "quit", rl.QUIT, None))
    return heed


def _says_first(real):
    """say 不先登记。"""
    def new(self, text):
        keep, self._away = self._away, False
        try:
            return real(self, text)
        finally:
            self._away = keep or self._away
    return new


def _never_shut(real):
    """等回音的时候不收口。"""
    def go(self):
        out = real(self)
        self._shut = self._shut and not self._open
        return out
    return go


def _no_echo(real):
    """受理过的停、取消还没有回音，也当步就走。"""
    def go(self):
        self._shut = True
        return self._do((self._bye, "quit", rl.QUIT, None))
    return go


def _any_echo(real):
    """不管是谁的回音，连补报也算，收到就当都有了。"""
    def got(self, ev, info):
        out = real(self, ev, info)
        self._pend = set()
        return out
    return got


def _old_words(real):
    def handback(self, ev, info):
        n = len(self.told)
        out = real(self, ev, info)
        for t in self.told[n:]:
            t["text"] = t["text"].replace("碗还拿稳着的话，可以再说一次放到哪儿；不然就取消，或者重来", "可以取消，或者重来")
        return out
    return handback


relay = lambda name, make: _swap(Relay, name, make)
FAULTS = (                                                          # (弄错的规矩, 怎么弄错)
    ("停、取消也排队", (relay("_press", _queue_stop), relay("_do", _do_queued))), ("停以前说的不作废", (relay("_void", _keep_line),)), ("作废了不回一声", (relay("_void", _silent_void),)), ("说了停、取消不等真的停下", (relay("on_tick", _no_wait),)), ("收到停住了，就当取消也有回音", (relay("_on_paused", _lost_wait),)), ("一步处理好几句", (relay("on_tick", _all_at_once),)),
    ("被拒了不退回去", (relay("_on_refused", _no_rollback),)), ("只认带 asked 的拒绝", (relay("_on_refused", _only_asked),)), ("没等确定接了就说清楚", (relay("_send", _eager),)),
    ("票在收到的时候验", (relay("answer", _ticket_on_arrival),)), ("没带票的当成人说的", (relay("answer", _takes_none),)), ("慢上层能发命令", (relay("answer", _slow_commands),)), ("被拒的换也动票", (relay("_on_refused", _refused_swap_voids),)), ("票不作废", (relay("_do", _never_voids_ticket),)), ("停着也发票", (relay("_ask", _asks_while_paused),)), ("停过再继续不重新问", (relay("_on_unpaused", _no_reask),)), ("重来以后重号", (relay("start", _resets_number),)),
    ("停着时说地方先记着", (relay("_do", _remembers_while_paused),)), ("闲着单说地方名也放", (relay("_do", _place_alone),)), ("问着时说放到盘子，卡片没了", (relay("_do", _as_whole),)), ("只放到盘子，卡片接着做", (relay("_do", _only_continues),)), ("对得上两个也猜一个", (lambda: mock.patch.object(rg, "check_cards", _guesses(rg.check_cards)),)),
    ("没停着说继续也叫人取消", (relay("_on_refused", _hints_always),)), ("锁住了还叫人取消", (relay("_on_refused", _hint_when_locked),)), ("复位时说的停带进下一轮", (relay("start", _carries_over),)), ("还没开始就说停，报错", (relay("_press", _press_when_closed),)), ("重来时后面说的话丢了", (relay("start", _drops_line),)), ("早答下一次还认", (relay("on_tick", _early_keeps),)), ("早答算第一次", (relay("_do", _first_early),)), ("照卡片时没说放好了", (relay("_on_clear", _placed_twice),)),
    ("装的时候不查开关和去向", (_skip_check("check_flow"),)), ("装的时候不查卡片", (_skip_check("check_cards"),)), ("空着就结束", (_swap(rg.Waiting, "idle", _idle),)), ("没有开手里有碗不乱接话", (_swap(Pausable, "_unfit", lambda real: lambda self, text: None),)), ("没有开放完一律退开", (_swap(HoldMiddle, "_rested", lambda real: lambda self: _plain(self, real)),)),
    ("打字的人听到没做成也不重来", (_swap(es.Human, "see", _deaf),)), ("重来以后接着往下打", (_swap(es.Human, "next", _carries_on),)), ("同一轮打第四次", (lambda: mock.patch.object(es.Human.__init__, "__defaults__", (es.SCRIPT, 4, es.QUIET)),)), ("卡住了也一直等", (_swap(es.Human, "stuck", lambda real: lambda self, now: False),)),
    ("取消以后送来的拿稳了照样记", (relay("_ask", _records_ask),)), ("收到取消了不再清一次", (relay("_on_cancelled", _keeps_state),)), ("上面两处都没有", (relay("_ask", _records_ask), relay("_on_cancelled", _keeps_state))), ("停也当成取消，不记要问", (relay("_ask", _stop_is_cancel),)), ("取消时把排着的新话也清掉", (relay("_on_cancelled", _clears_line),)),
    ("上一次按的没有回音就不再按", (relay("_press", _press_once),)), ("收到回音一样样划掉", (relay("_on_paused", _cross_off("stop")), relay("_on_cancelled", _cross_off("cancel")))), ("全靠现问中间层，不留记号", (_asks_only,)), ("不再按，又一样样划掉（原来的写法）", (relay("_press", _press_once), relay("_on_paused", _cross_off("stop")), relay("_on_cancelled", _cross_off("cancel")))),
    ("Ctrl+C 的处理函数里直接说退出", (relay("leave", lambda real: lambda self: self.say(rl.QUIT)),)), ("新的一轮开始时不看标志", (relay("start", _blind_start),)), ("登记了退出就排队", (relay("_heed", _queues_up),)), ("说话时不先登记退出", (relay("say", _says_first),)), ("退出时不收口", (relay("_go", _never_shut),)), ("退出时不等回音", (relay("_go", _no_echo),)), ("旧回音、补报也当成新按的回音", (relay("_on_paused", _any_echo), relay("_on_cancelled", _any_echo))),
    ("走了以后说的话不回", (relay("_too_late", lambda real: lambda self, text, who: self._hear_down(text, who)),)), ("取两个长度不拿锁", (relay("so_far", lambda real: lambda self: (len(self.heard), len(self.told))),)),
    ("放超时的回话漏了再说一次", (relay("_on_handback", _old_words),)), ("Ctrl+C 一按就硬断", (lambda: mock.patch.object(rg, "quit_first", lambda r: signal.default_int_handler),)),
    ("时刻表晚一步说", (lambda: mock.patch.object(bd, "times", _late(bd.times)),)), ("停的那句先按再说", (lambda: mock.patch.object(eb, "drive", _press_first(eb.drive)),)))


def _plain(self, real):
    with mock.patch.object(self, "lift_off", FLOW["lift_off"]):
        return real(self)


def _late(real):
    def times(m, cut=None):
        t = real(m, cut)
        return dict(t, when={k + 1: v for k, v in t["when"].items()})
    return times


def _press_first(real):
    """停在那一步的话之前就按：在前一步结清以后。"""
    def drive(*a, late=None, **k):
        return real(*a, late={s - 1: v for s, v in (late or {}).items()}, **k)
    return drive


REAL = ("收到停住了，就当取消也有回音", "上一次按的没有回音就不再按", "收到回音一样样划掉", "全靠现问中间层，不留记号", "不再按，又一样样划掉（原来的写法）",
        "Ctrl+C 的处理函数里直接说退出", "新的一轮开始时不看标志", "登记了退出就排队", "说话时不先登记退出", "退出时不收口", "退出时不等回音", "旧回音、补报也当成新按的回音", "走了以后说的话不回", "取两个长度不拿锁")      # 这几种要靠结果对不上查出来，跑到报错的不算


CRASH = "跑到报错："                                                # 检查里接住的报错都这样开头


@contextmanager
def _all(*patches):
    with patches[0]():
        if len(patches) == 1:
            yield
        else:
            with _all(*patches[1:]):
                yield


def caught(job):
    """弄错第 i 种 → {哪条检查: (问题几个, 第一个)}。"""
    i, root = job
    out = {}
    with _all(*FAULTS[i][1]):
        for name, f in CHECKS:
            if f is spoiled:                                        # 查的是核对的程序，和规矩弄没弄错无关
                continue
            try:
                bad = f(root, 2) if f is replays else f(root, 40) if f is shouting else f(root, few=True) if f in (midstep, burst, leaving) else f(root)
            except Exception as e:                                  # 弄错以后跑到报错，也是查出来了（REAL 里的不算）
                bad = [f"{CRASH}{type(e).__name__}：{e}"]
            if FAULTS[i][0] in REAL:
                bad = [x for x in bad if not x.startswith(CRASH)]
            if bad:
                out[name] = (len(bad), str(bad[0])[:300])
    return out


def run_check(job):
    name, root, part = job
    return name, dict(CHECKS)[name](root, *([part] if part else []))


def items(tmp, jobs=None):
    """→ [(名称, 过不过, 看到了什么)]。tmp：可以随便写的空目录。"""
    root = str(rg.teach(Path(tmp) / "memory"))
    with Pool(jobs or min(14, os.cpu_count()), initializer=syn._threads) as pool:
        jobs = [(c, root, part) for c, _ in CHECKS for part in ([(i, PARTS[c]) for i in range(PARTS[c])] if c in PARTS else [None])]
        a, b = pool.imap_unordered(run_check, jobs, chunksize=1), pool.imap(caught, [(i, root) for i in range(len(FAULTS))], chunksize=1)
        checks = {c: [] for c, _ in CHECKS}
        for name, bad in a:
            checks[name] += bad
        faults = list(b)
        from cerebel.evaluation.entry_b_quit import tally
        counts = {"按 Ctrl+C": "。" + "，".join(f"{k} {v}" for k, v in pool.apply(tally, (root,)).items())}
    out = [(name, not checks[name], f"{(f.__doc__ or '').split(chr(10))[0].strip()}有问题的 {len(checks[name])} 个 {checks[name][:2] or ''}{counts.get(name, '')}") for name, f in CHECKS]
    missed = [FAULTS[i][0] for i, x in enumerate(faults) if not x]
    out.append(("每条规矩故意弄错一次，都查得出", not missed, f"{len(FAULTS)} 种，没查出的 {len(missed)} 种 {missed or ''}。各由哪条查出：" + "；".join(f"{FAULTS[i][0]} → {'、'.join(x) or '没有'}" for i, x in enumerate(faults))))
    return out


@cache
def fake_root():
    d = tempfile.mkdtemp(prefix="cerebel_entry_")
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    return str(rg.teach(d))


def main():
    with tempfile.TemporaryDirectory() as d:
        res = items(Path(d))
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"新入口乙的合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    assert (NAMES, State().card, Command("pause").kind, sb.LiveClock.__name__) == ({1: "炉子", 5: "柜顶", 9: "盘子"}, None, "pause", "LiveClock")
    main()
