"""停、继续、换、取消 · 乙的合成检查和假批次（设计见 docs/gen2/stop_go.md 第 13 节和"乙"那一节），不开仿真。

    python -m cerebel.evaluation.stopgo_b_synth
真的执行器、Pausable、LiveClock、运行循环和记录的写法；场景和策略是假的，沿用 pause_synth（基本指令）、stopgo_synth（整串）。外面停住的步（爪子命令恰好是 0），剧本的钟也停。
写法同 stopgo_synth：每条检查 → 问题列表（CHECKS），先在真代码上应当一个问题都没有；再把每条规矩故意弄错一次（FAULTS），同一批检查应当查得出。
fake_record(name, task)  清单里的一项 → 一个假记录：给 scripts/gen2_stopgo_b.py 从算分母到报表走完整条管线用，同编号的几支到停点为止逐位相同
"""
import copy
import json
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
from functools import cache, partial
from multiprocessing import Pool
from pathlib import Path
from unittest import mock

import numpy as np

from cerebel.config import ROOT, Config
from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.evaluation import adopt_synth as ad
from cerebel.evaluation import edge_synth as es
from cerebel.evaluation import pause_design as pa
from cerebel.evaluation import pause_synth as ps
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation import stopgo as sg
from cerebel.evaluation import stopgo_b as sb
from cerebel.evaluation import stopgo_b_design as bd
from cerebel.evaluation import stopgo_b_stats as bs
from cerebel.evaluation import stopgo_fix_synth as fix
from cerebel.evaluation import stopgo_synth as syn
from cerebel.evaluation.handoff import Kit
from cerebel.evaluation.pickwait_flow import FLOW
from cerebel.evaluation.redirect_design import SOURCES
from cerebel.protocols import CONTINUE
from cerebel.runtime import pickwait
from cerebel.runtime.pause import PAUSED, RUN, Pausable
from cerebel.runtime.pickwait import HoldMiddle

NEVER, TOP = 10 ** 9, 5
REGION = ad.LOW                                                     # 开炉子的起始区域：比手低，移位不抬，直接平移
fresh = es.fresh                                                    # 种子 → 刚设成这个种子的随机流的摘要（CPU）


# ======================================================================
# 假场景
# ======================================================================
class World(syn.World):
    """爪子命令恰好是 0 的步是外面停住的：剧本的钟不走，手照样听命令。during(k)：停的第 k 步，碗比起点高多少、两指开度。"""

    def step(self, cmd):
        self.frozen = lambda: cmd[6] == 0
        return super().step(cmd)


class ChainLog(fix.SynLog):
    """取消以后的步，pause 记 −1（同 stopgo.StopLog）。"""

    def before_layer(self, mid, inner, action, cmd):
        super().before_layer(mid, inner, action, cmd)
        self.rows["pause"][-1] = np.int16(mid.now["held"] if mid.now["mode"] != "still" else -1)

    def record(self, meta):
        return super().record(dict(meta, n_steps=len(self.rows["action_cmd"])))


def script(up=None, wide=None, opens=syn.OPEN_AT, place=100, lit=230, target=TOP, turn=NEVER, shut=syn.CLOSE_AT):
    """默认：第 20 步抓到，第 40 步说放哪儿，第 109 步报放好，第 169 步停满，抬到第 189 步，移位，第 239 步炉子开好。turn：开炉子时第几步起合爪。"""
    return base.Script(up=up, wide=wide, grip=lambda t: 1.0 if shut <= t < min(opens, place + 5) or t >= turn else -1.0, preds={target: base.late(place), 8: base.late(lit)})


def task_of(arm="A", t=1, target=TOP, ep=0):
    return dict(bd._chain(arm, target, ep, t), scene_name="假的")


def play(task, sc=None, during=None, lid=None, clock=None, region=REGION, world=None):
    """→ 整串的一个假记录。"""
    w = world or World(sc or script(target=task["target"]), lid, during)
    kit = base.kit_of(w)
    kit.policy = syn.Still(w, kit.cfg.n_action_steps)
    kit.regions = {**kit.regions, pd.STOVE: region}
    log = ChainLog(w)
    return log.record(dict(task, **sb.run_chain(w, kit, task, None, log, clock or sb.LiveClock)))


def look(rec, region=REGION):
    """→ (推出来的, 问题)。"""
    x, _, bad = bs.chain_check(rec, region, Fresh())
    return x, bad


class Fresh(dict):
    def __missing__(self, seed):
        self[seed] = _fresh(seed)
        return self[seed]


@cache
def _fresh(seed):
    return fresh(seed)


def play_basic(scene, task):
    """→ 基本指令的一个假记录，走真的 run_basic。"""
    import torch
    cfg = Config()
    kit = Kit(ps.FakePolicy(scene, cfg.n_action_steps), cfg, lambda s: torch.zeros(512), None, dict(zip(ps.TEXTS, ps.GOALS)), {}, LIBERO_OSC_ACTIONS)
    log = ps.SynLog(scene)
    r = sg.run_basic(scene, kit, task, ps.TEXTS[scene.k], ps.GOALS, None, log=log)
    rec = log.arrays({**task, **r})
    return dict(rec, meta=json.loads(str(rec["meta"])))


def basic_task(arm, k, e, t=None):
    x = bd._basic(arm, k, e, bd.stops("basic")[bd.key(k, e)])
    return x if t is None else dict(x, t=t)


def group(k, e, make, arms=None):
    """同编号的几支。arms 不给：照规矩，到点还在做才有 C、D。"""
    A = play_basic(make(), basic_task("A", k, e))
    on = bd.alive(A["meta"]["first"], A["meta"]["t"])
    return {"A": A, **{w: play_basic(make(), basic_task(w, k, e)) for w in (arms if arms is not None else "CD" if on else "")}}, on


@cache
def U(kind):
    return np.random.default_rng(bd.U_SEED if kind == "basic" else bd.U_CHAIN).random((len(bd.CAPS) if kind == "basic" else len(SOURCES), 100))


# ======================================================================
# 检查
# ======================================================================
def say(bad, tag=""):
    return lambda cond, what: None if cond else bad.append(f"{tag}{what}")


def stopping(root):
    """停点从写死的表另算；首次成立早一步、正好、晚一步，进不进分母；A 不喊停，D 不停，C 停满 80 步。"""
    bad = []
    ok = say(bad)
    ok(all((np.array(bd.table()[k]) == U(k)).all() for k in ("basic", "chain")), "存着的随机表和重新生成的不同")
    want = {bd.key(k, e): 1 + int(np.floor(U("basic")[k][e] * bd.CAPS[k])) for k in range(11) for e in range(100)}
    ok(bd.stops("basic") == want and all(1 <= want[bd.key(k, e)] <= bd.CAPS[k] for k in range(11) for e in range(100)), "基本指令的停点")
    ok(bd.stops("chain") == {bd.key(k, e): 1 + int(np.floor(U("chain")[i][e] * 340)) for i, k in enumerate((1, 5, 9)) for e in range(100)}, "整串的停点")
    old = ROOT / "runs/libero/names_aug_objaug/eval_ep0100_n50_s0/results.json"
    if old.exists():                                                # 上限由旧评估另算
        per = json.loads(old.read_text())["per_instruction"]
        ok(tuple(int(np.quantile([e["steps"] for e in r["episodes"] if e["success"]], 0.9, method="higher")) for r in per) == bd.CAPS, "上限 N 和旧评估算出来的不同")
    for k, e in ((5, 0), (0, 3), (3, 1)):                           # 停在一块的什么地方不一样
        t = want[bd.key(k, e)]
        for d in (-1, 0, 1, 40, None):
            if t + (d or 0) < 1:
                continue
            first = None if d is None else t + d
            R, on = group(k, e, lambda first=first: ps.FakeScene(k, lambda s: first is not None and s.t - s.hold >= first))
            due = d is None or d > 0
            tag = f"#{k} {e} 号，t = {t}，第 {first} 步首次成立"
            row = bs.basic_rows(R)
            ok(R["A"]["meta"]["first"] == first and on == due == row["alive"] and set(R) == set("ACD" if due else "A"), f"{tag}：进不进分母 {on}")
            _, x = bs.basic_check(R, U("basic"), due, Fresh())
            ok(not x, f"{tag}：{x[:3]}")
            ok(not R["A"]["held"].any() and R["A"]["meta"]["events"][-1]["kind"] in ("done", "timeout") and not R["A"]["meta"]["layer"], f"{tag}：A 停过")
            if due:
                C, D = R["C"], R["D"]
                ok((np.flatnonzero(C["held"]) + 1).tolist() == list(range(t + 1, t + 81)) and not D["held"].any() and not D["meta"]["layer"], f"{tag}：C 该停第 t+1～t+80 步，D 不该停")
                ok([s["step"] for s in C["meta"]["samples"] if s["step"] > t][0] == t + 81 and [s["step"] for s in D["meta"]["samples"] if s["step"] > t][0] == t + 1, f"{tag}：重算在哪一步")
                if d is not None:
                    ok(row["first"] == dict.fromkeys("ACD", first) and all(row["success"].values()), f"{tag}：首次成立 {row['first']}")
            try:                                                    # 已经做成的还去停：直接报错，不许混进来
                play_basic(ps.FakeScene(k, lambda s: first is not None and s.t - s.hold >= first), basic_task("C", k, e))
                ok(due, f"{tag}：已经做成了还能停")
            except RuntimeError:
                ok(not due, f"{tag}：还没做成就报错")
    # 成立过、没有连续 10 步：做成和分母都只看首次成立
    t = want[bd.key(5, 0)]
    R, on = group(5, 0, lambda: ps.FakeScene(5, lambda s: s.t - s.hold == t - 5))
    ok(not on and bs.basic_rows(R)["success"] == {"A": True} and not R["A"]["meta"]["ten"], "成立过一步、之后没了：该算做成，不进分母")
    R, on = group(5, 0, lambda: ps.FakeScene(5, lambda s: s.t - s.hold == t + 30))
    ok(on and bs.basic_rows(R)["success"] == dict.fromkeys("ACD", True) and not R["C"]["meta"]["ten"], "到点以后成立过一步、没有连续 10 步：该算做成")
    return bad


@cache
def plain(target=TOP):
    rec = play(task_of("A", 1, target))
    return rec, bs.walk(rec, REGION)


def clock_at(t):
    """整串停在第 t 步：说话离 f、收尾离最后一件，都是没停的 20 步；去掉停的那段，和没停过的一样。"""
    a, x = plain()
    c, bad = play(task_of("C", t)), []
    ok, (y, wrong) = say(bad, f"停在第 {t} 步（{x['at'][t]}）："), look(c)
    ok(not wrong, str(wrong[:3]))
    live = c["pause"] == 0
    f, said, lit = c["meta"]["f"], next((s["step"] for s in c["meta"]["trace"] if s["what"] == "say" and s["text"] == bs.TEXT[TOP]), None), y["lit"]
    ok(said and int(live[f:said].sum()) == bd.WAIT and live[said - 1], f"f = {f}，第 {said} 步说放哪儿，中间没停的 {int(live[f:said or f].sum())} 步")
    ok(lit and int(live[lit:].sum()) == bd.TAIL, "最后一件报完成以后，没停的不是 20 步")
    # 剧本的钟：拿起后停着等的那段暂停时照走，抬手停过步数重新给满：这两段后面的步对不齐，总步数由 look 里另推的核
    more = int(a["count"][t - 1]) if x["at"][t] == "开炉子" else 0      # 炉子已经连续成立了几步才停的：恢复以后从 0 数
    ok((x["at"][t] in ("停着等", "抬手") or len(live) == len(a["pause"]) + bd.HOLD + more) and (~live).sum() == bd.HOLD and c["meta"]["finish"] == "plan_complete", f"一共 {len(live)} 步，停了 {(~live).sum()} 步，{c['meta']['finish']}")
    ok([s["text"] for s in c["meta"]["trace"] if s["what"] == "say"] == [s["text"] for s in a["meta"]["trace"] if s["what"] == "say"], "说的话不一样")
    if t == x["asked"]:                                             # 正好该说话的那一步：先说、先接下，再停，一个动作都没发
        ok(said == t and c["meta"]["layer"][0]["info"]["doing"] == bs.TEXT[TOP] and c["pause"][t] == 1 and not c["sampled"][t:t + bd.HOLD].any() and c["sampled"][t + bd.HOLD], "该先说、先接下，再停")
    return bad


def clocks(root):
    a, x = plain()
    bad = []
    ok = say(bad)
    ok(not look(a)[1], f"不停的那支：{look(a)[1][:3]}")
    ok((x["f"], x["asked"], x["placed"], x["rested"], x["lit"]) == (20, 40, 109, 169, 239) and set(x["at"][1:x["lit"]]) == set(bs.STAGES), f"剧本走到的：{ {k: x[k] for k in ('f', 'asked', 'placed', 'rested', 'lit')} }，{set(bs.STAGES) - set(x['at'])}")
    # 不停的时候和现成的 WaitPlanner 完全一样
    w = World(script())
    kit, log = base.kit_of(w), ChainLog(w)
    kit.policy, kit.regions = syn.Still(w, kit.cfg.n_action_steps), {**kit.regions, pd.STOVE: REGION}
    old = log.record(dict(task_of(), **sg.run_flow(w, kit, task_of(), None, log, **FLOW)))
    ok(set(old) == set(a) and not [k for k in a if k != "meta" and not bs.hs.same(a[k], old[k])] and all(a["meta"][k] == v for k, v in old["meta"].items()), "不停的时候，新的上层和 WaitPlanner 走得不一样")
    for t in range(1, x["lit"]):                                    # 到最后一件报完成之前，每一步都试
        bad += clock_at(t)
    # 点名的两个例子
    f = x["f"]
    for d, first, left in ((9, 1, 11), (19, None, 1)):
        c = play(task_of("C", f + d))
        said, picked = next(s["step"] for s in c["meta"]["trace"] if s["what"] == "say" and s["step"] > f), next(s["step"] for s in c["meta"]["events"] if s["kind"] == "picked")
        ok(said - (f + d + bd.HOLD) == left and (first is None or c["pause"][picked - 1] == first), f"停在 f + {d}：恢复以后再过 {said - (f + d + bd.HOLD)} 步说，报拿稳在停的第 {c['pause'][picked - 1]} 步")
    # 正好最后一件报完成那一步喊停：不在分母里。停着的时候钟不走、不收尾；喊继续时没有活，回一句，结束
    c = play(task_of("C", x["lit"]))
    ok(not bd.alive(x["ended"], x["lit"]) and c["meta"]["finish"] == "refused:no_work" and len(c["pause"]) == x["lit"] + bd.HOLD + 1 and (c["pause"][x["lit"]:] > 0).all(), f"停在最后一件报完成那一步：{c['meta']['finish']}，{len(c['pause'])} 步")
    return bad


def losing(root):
    """停着的时候没拿稳的两种；中途抖一下的不算；都算进分母。"""
    bad, hold = [], (0.05, 0.01)
    t, a = 60, plain()[0]                                           # 放的路上，碗在手里
    slip = lambda *ks: lambda k: (0.0, 0.01) if k in ks else hold
    cases = (("不抖", (), None, None), ("第 6～15 步", range(6, 16), t + 15, t + 15), ("从第 1 步起", range(1, 81), t + 10, t + 10), ("只有第 80 步", (80,), t + 80, t + 81), ("只有第 79 步", (79,), t + 80, t + 81), ("第 71 步", (71,), t + 80, t + 81), ("第 70 步", (70,), None, None), ("第 6～14 步", range(6, 15), None, None),
             ("第 71～80 步", range(71, 81), t + 80, t + 80))
    for name, ks, step, end in cases:
        c = play(task_of("C", t), during=slip(*ks))
        x, wrong = look(c)
        ok = say(bad, f"停着时没拿稳，{name}：")
        ok(not wrong, str(wrong[:3]))
        got = [(e["step"], e["info"]["why"], e["info"]["window"]) for e in c["meta"]["events"] if e["kind"] == "handback"]
        went = [e["step"] for e in c["meta"]["events"] if e["kind"] == "unpaused"]
        if step is None:
            ok(not got and went == [t + bd.HOLD] and c["meta"]["finish"] == "plan_complete" and x["lost"] is None, f"不该交还 {got}")
            continue
        T = len(c["pause"])
        ok(got == [(step, "unsure", "paused")] and T == end and not went and c["meta"]["finish"] == "handback:unsure:paused" and c["meta"]["lock"]["why"] == "unsure", f"交还 {got}，{T} 步，应在第 {step} 步报、第 {end} 步结束")
        ok((c["action_cmd"][t:, 6] == 0).all() and not c["sampled"][t:].any() and c["pause"][t:].tolist() == list(range(1, T - t + 1)) and x["lost"] == ("继续时" if end == t + 81 else "停着时"), "停的那些步、最后多发的那一步")
        row = bs.chain_row({"A": a, "C": c}, {"A": bs.walk(dict(a, meta=dict(a["meta"], t=t)), REGION), "C": x})
        ok(row["alive"] is False or row["success"]["C"] is False and row["lost"] == x["lost"] and not row["resumed"], f"该算进分母、没做成 {row}")
    # 停在拿起后停着等的那段：里面自己查、自己报，暂停的时候也当步结束
    for name, t, gone, window, step in (("头一窗", 22, (26, 27), "first", 30), ("中途", 25, (45, 999), "middle", 54), ("中途，刚报拿稳就掉", 25, (31, 999), "middle", 40)):
        c = play(task_of("C", t), sc=script(up=lambda s, gone=gone: 0.05 if s >= 20 and not gone[0] <= s < gone[1] else 0.0))
        x, wrong = look(c)
        ok = say(bad, f"停着等的时候没拿稳，{name}：")
        ok(not wrong, str(wrong[:3]))
        ok(c["meta"]["finish"] == f"handback:unsure:{window}" and len(c["pause"]) == step and x["ended"] == step and x["lost"] == "停着时" and x["at"][t] == "停着等" and (c["pause"][t:] > 0).all() and c["meta"]["lock"] is None, f"{c['meta']['finish']}，{len(c['pause'])} 步，应为第 {step} 步；{x['lost']}")
    return bad


DROP_AT = {"空着": (8, "empty", None), "没抓到": (17, "maybe", "maybe_held"), "拿着碗，停着等": (35, "caught", None), "拿着碗，还没报拿稳": (25, "caught", None), "拿着碗，放的路上": (60, "caught", None), "松过手": (107, "loose", "not_clear"), "停满": (140, "loose", "not_clear"),
           "抬手": (180, "loose", "not_clear"), "移位": (195, "empty", None), "不知道": (235, "unknown", None)}


def dropping(root):
    """取消以后上层一句话都不说，走满 100 步才结束；手的五种状态各走一遍；再查没拿稳的也走满。"""
    bad = []
    for name, (t, hand, lock) in DROP_AT.items():
        for shaky in (False, True) if hand == "caught" else (False,):
            x = play(task_of("X", t), sc=script(opens=105, turn=225), during=(lambda k: (0.0, 0.01) if k == 4 else (0.05, 0.01)) if shaky else None)
            w, wrong = look(x)
            ok, m, due = say(bad, f"取消，{name}{'，没拿稳' if shaky else ''}："), x["meta"], "unsure" if shaky else lock
            ok(not wrong, str(wrong[:3]))
            ok(len(x["pause"]) == t + 100 and m["finish"] == "watched" and (x["pause"][t:] == -1).all(), f"走了 {len(x['pause']) - t} 步，{m['finish']}")
            ok(not [s for s in m["trace"] if s["what"] == "say" and s["step"] > t] and not [c for c in m["commands"] if c["step"] > t and c["kind"] != "finish"], "取消以后还说话")
            ok(bs.HANDS[x["hand"][t]] == hand and (m["lock"] or {}).get("why") == due, f"手的状态 {bs.HANDS[x['hand'][t]]}，锁 {m['lock']}")
            kinds = [(e["step"] - t, e["kind"]) for e in m["events"] if e["step"] >= t and e["kind"] != "stalled" and (e["step"] > t or e["kind"] == "cancelled")]
            ok(kinds == [(0, "cancelled")] + ([(10, "handback" if shaky else "cancelled")] if hand == "caught" else []), f"报的事 {kinds}")
    return bad


def arms_of(k, e):
    """假批次里的一个整串编号 → (几支, 几支推出来的, 到点还在不在做)。"""
    A = fake_record("flow", dict(bd._chain("A", k, e, bd.stops("chain")[bd.key(k, e)])))
    R = {"A": A}
    on = bs.walk(A, REGION)["ended"]
    on = bd.alive(on, A["meta"]["t"])
    if on:
        R.update({w: fake_record(n, dict(bd._chain(w, k, e, A["meta"]["t"]))) for w, n in (("C", "flow_c"), ("X", "drop"))})
    return R, on


def chains(root, n=40):
    """随机的整串：真的执行器走出来的，和照剧情另推的，每一步、每一件事都一样。"""
    bad, seen = [], Counter()
    for e in range(n):
        for i, k in enumerate(SOURCES):
            R, on = arms_of(k, e)
            X = {}
            for w, r in R.items():
                X[w], wrong = look(r)
                seen[X[w]["finish"]] += 1
                bad += [f"{k} 的 {e} 号，{w}：{x}" for x in wrong[:3]]
            if not bad:
                bad += [f"{k} 的 {e} 号：{x}" for x in bs.chain_group(R, U("chain"), on, on, X, i)[1]]
                if on:
                    seen[X["C"]["stop"]] += 1
                    seen[X["C"]["lost"]] += 1
                    seen[f"锁 {X['X']['lock']}"] += 1
    if n >= 40:
        want = {*bs.STAGES, "停着时", "继续时", "plan_complete", "handback:not_picked", "handback:timeout", "handback:not_clear", "handback:unsure:first", "handback:unsure:last", "watched", "锁 maybe_held", "锁 not_clear", "锁 unsure", "锁 None"}
        bad += [f"没走到：{want - set(seen)}"] if want - set(seen) else []
    return bad


def basics(root, n=3):
    bad = []
    for k in range(11):
        for e in range(n):
            R, on = group(k, e, partial(ps.fake_scene, k, e))
            bad += [f"#{k} {e} 号：{x}" for x in bs.basic_check(R, U("basic"), on, Fresh())[1][:3]]
    return bad


def spoiled(root):
    """记录故意改坏一处，核对每一种都查得出。"""
    bad, tiny = [], lambda v: np.nextafter(v, np.inf)

    def put(w, k, i, v):
        def f(R):
            R[w][k][i] = v(R[w][k][i]) if callable(v) else v
        return f
    meta = lambda w, **kw: lambda R: R[w]["meta"].update(kw)
    # 整串
    t, k, e = 60, TOP, 0
    u = np.zeros((3, 100))
    u[1, 0] = (t - 0.5) / bd.CHAIN_CAP                              # 让公式恰好给出 t
    R0 = {w: play(task_of(w, t)) for w in "ACX"}
    R1 = {w: play(task_of(w, 175)) for w in "AC"}                   # 抬手时停
    u1 = u.copy()
    u1[1, 0] = 174.5 / bd.CHAIN_CAP

    def chain(R, U_, on=True, drops=True):
        X, out = {}, []
        for w, r in R.items():
            X[w], b = look(r)
            out += b
        return out or bs.chain_group(R, U_, on, drops, X, 1)[1]
    ev = lambda w, kind: lambda R: R[w]["meta"].update(events=[y for y in R[w]["meta"]["events"] if y["kind"] != kind])
    noise = lambda w, i: lambda R: R[w]["meta"]["samples"][i].update(noise="0" * 16)
    faults = {"停点错一步": (lambda R: [r["meta"].update(t=t + 1) for r in R.values()], {}), "前缀的状态差一位": (put("C", "state_obj_pos", (t, 1, 0), tiny), {}), "前缀的命令差一位": (put("X", "action_cmd", (30, 0), tiny), {}), "停住的命令差一点": (put("C", "action_cmd", (t + 5, 1), 1e-6), {}),
              "停着时爪子不是 0": (put("C", "action_cmd", (t + 5, 6), 1e-3), {}), "停着时内部目标动了": (put("C", "gripper_action", (t + 7, 0), 0.5), {}), "停着时采了样": (put("C", "sampled", t + 3, True), {}), "少停一步": (put("C", "pause", t + 79, 0), {}),
              "随机流不同": (noise("C", -1), {}), "第一次的随机流不是种子的": (noise("A", 0), {}), "观测历史": (lambda R: R["C"]["meta"]["samples"][5].update(hist="x"), {}), "谓词改一步": (put("C", f"pred{TOP}", 183, False), {}), "最后一步的谓词": (put("C", f"pred{TOP}", -1, False), {}), "炉子的谓词": (put("A", "pred_stove", 235, False), {}),
              "手的状态": (put("C", "hand", 30, 0), {}), "取消以后动了": (put("X", "action_cmd", (t + 50, 0), 0.1), {}), "取消以后采样": (put("X", "sampled", t + 50, True), {}), "取消报的做完": (lambda R: next(y for y in R["X"]["meta"]["events"] if y["kind"] == "cancelled")["info"].update(finished=[pd.PICK]), {}),
              "取消以后没有再报": (lambda R: R["X"]["meta"]["events"].pop(), {}), "锁的记录": (meta("X", lock={"why": "unsure", "rise": None}), {}), "少报一件继续": (ev("C", "unpaused"), {}), "报的事重了": (lambda R: R["C"]["meta"]["events"].insert(1, R["C"]["meta"]["events"][0]), {}),
              "上层多说一句": (lambda R: R["C"]["meta"]["commands"].insert(2, {"step": 70, "kind": "instruct", "instruction": pd.STOVE}), {}), "怎么结束": (meta("C", finish="watched"), {}), "分母里没有它，却跑了": (lambda R: None, {"on": False}), "少一支": (lambda R: R.pop("C"), {}), "不该取消的取消了": (lambda R: None, {"drops": False}),
              "计数": (put("A", "count", 105, 0), {}), "最后一步丢了": (lambda R: R["C"].update({y: v[:-1] for y, v in R["C"].items() if isinstance(v, np.ndarray) and len(v) in (len(R["C"]["pause"]), len(R["C"]["pause"]) + 1)}), {})}
    lifts = {"抬手的目标变了": put("C", "action_cmd", (175 + 80 + 12, 2), lambda v: v + 0.02), "没验过就平移": put("C", "phase", 175 + 80 + 3, 1), "抬手的净升高": lambda R: R["C"]["meta"]["lifts"][0].update(rise=0.07), "抬手多记一次": lambda R: R["C"]["meta"]["lifts"].append(R["C"]["meta"]["lifts"][0]), "抬手步数没有重新给满": put("C", "lift", 175 + 80, 7)}
    bad += [f"没改坏的整串却报了：{x[:3]}" for x in (chain(R0, u), chain(R1, u1, drops=False)) if x]
    for name, (f, kw), R, U_ in [(n, v, R0, u) for n, v in faults.items()] + [(n, (f, {"drops": False}), R1, u1) for n, f in lifts.items()]:
        R = copy.deepcopy(R)
        f(R)
        bad += [] if caught_by(lambda R=R, U_=U_, kw=kw: chain(R, U_, **kw)) else [f"整串改坏（{name}），没有查出来"]
    # 基本指令
    k, e = 5, 0
    R0, on = group(k, e, lambda: ps.FakeScene(5, lambda s: s.x > 120))
    t = R0["A"]["meta"]["t"]
    at = lambda w: next(i for i, y in enumerate(R0[w]["meta"]["samples"]) if y["task"] == t + 1)
    faults = {"停点错一步": lambda R: [r["meta"].update(t=t + 1) for r in R.values()], "C 停点错一步": lambda R: R.update(C=play_basic(ps.FakeScene(5, lambda s: s.x > 120), basic_task("C", k, e, t + 1))), "D 其实停了": lambda R: R.update(D=dict(R["C"], meta=dict(R["C"]["meta"], arm="D"))), "A 其实停了": lambda R: R.update(A=dict(R["C"], meta=dict(R["C"]["meta"], arm="A"))),
              "前缀的状态差一位": put("D", "state_obj_pos", (t, 0, 0), tiny), "停住的命令差一点": put("C", "action_cmd", (t + 5, 1), lambda v: v + 1e-6), "停着时爪子不是 0": put("C", "action_cmd", (t + 5, 6), 1e-3), "停着时内部目标动了": put("C", "gripper_action", (t + 60, 0), tiny), "停着时读了谓词": put("C", "own", t + 5, 0),
              "重算那次的随机流": noise("C", at("C")), "D 重算那次的随机流": noise("D", at("D")), "第一次的随机流不是种子的": noise("A", 0), "谓词改一步": put("A", "own", t + 20, 1), "首次成立": meta("A", first=t + 3), "少一支": lambda R: R.pop("D"), "少报一件继续": ev("C", "unpaused"), "停了几步": lambda R: R["C"]["meta"]["layer"][1]["info"].update(steps=79)}
    check = lambda R, on=True: bs.basic_check(R, U("basic"), on, Fresh())[1]
    bad += [f"没改坏的基本指令却报了：{check(R0)[:3]}"] if not on or check(R0) else []
    bad += [] if check(R0, False) else ["分母里没有它，却跑了 C、D，没有查出来"]
    for name, f in faults.items():
        R = copy.deepcopy(R0)
        f(R)
        bad += [] if caught_by(lambda R=R: check(R)) else [f"基本指令改坏（{name}），没有查出来"]
    return bad


def caught_by(f):
    try:
        return bool(f())
    except Exception:                                               # 坏得算不下去，也是查出来了
        return True


def scoring(root):
    """配对差、区间、阶段小计的手算例子。"""
    bad = []
    ok, g = say(bad), np.random.default_rng(5)
    rows = []
    for k in range(11):
        for e in range(100):
            a, c, d = (bool(x) for x in g.random(3) < (0.8, 0.7, 0.75))
            on = bool(g.random() < 0.85)
            rows.append({"instr": k, "episode": e, "start": e % 50, "t": 1, "alive": on, "success": {"A": a, **({"C": c, "D": d} if on else {})}})
    T, pick = bs.tests(rows), np.random.default_rng(20270203).integers(0, 50, (10000, 11, 50))
    on = np.array([r["alive"] for r in rows]).reshape(11, 100)
    y = {w: np.array([r["success"].get(w, 0) for r in rows]).reshape(11, 100).astype(int) for w in "ACD"}
    for p, a, b, ks in (("C-A", "C", "A", range(11)), ("C-D", "C", "D", range(11)), ("D-A", "D", "A", range(11)), ("C-A rest", "C", "A", [k for k in range(11) if k != 6])):
        D = (y[a] - y[b]) * on
        v = T["pairs"][p]
        slow = [np.mean([sum(D[k, s] + D[k, s + 50] for s in pick[i, k]) / sum(int(on[k, s]) + int(on[k, s + 50]) for s in pick[i, k]) for k in ks]) for i in range(60)]
        fast = np.mean([np.array([D[k, :50] + D[k, 50:]])[0][pick[:, k]].sum(1) / (on[k, :50].astype(int) + on[k, 50:])[pick[:, k]].sum(1) for k in ks], axis=0)
        ok(np.allclose(slow, fast[:60], atol=1e-12) and np.allclose(v["ci"], np.quantile(fast, [0.025, 0.975]), atol=1e-12), f"{p} 的区间：分母要跟着重抽的起点重算，11 条等权")
        ok(abs(v["diff"] - np.mean([D[k].sum() / on[k].sum() for k in ks])) < 1e-12 and v["n"] == on[list(ks)].sum() and v["lost"] == (D[list(ks)] < 0).sum() and v["won"] == (D[list(ks)] > 0).sum(), f"{p} 的差：每条先按到点还在做的算，再等权")
        ok(all(v["each"][k]["p"] == bs.mcnemar_exact(int((D[k] > 0).sum()), int((D[k] < 0).sum())) for k in ks), f"{p} 的 McNemar")
    ok(sum(T["before"].values()) == (~on).sum() and T["total"] == 1100, "喊停之前已做完的个数")
    mk = lambda k, stage, a, c, on=True, **kw: {"target": k, "alive": on, "stage": stage, "success": {"A": a, "C": c}, "lost": None, "stuck": False, "resumed": True, "locked": None, **kw}
    ch = [mk(1, "停满", 1, 0), mk(1, "停满", 1, 1), mk(5, "抬手", 1, 0, stuck=True), mk(5, "移位", 0, 1), mk(5, "移位", 1, 1), mk(9, "停着等", 1, 0, lost="停着时", resumed=False), mk(9, "停着等", 1, 1, on=False)]
    H = bs.chain_tests(ch)
    ok(H["exact"] == [-1, 2] and {k: v["n"] for k, v in H["each"].items()} == {1: 2, 5: 3, 9: 1} and H["each"][9]["before"] == 1 and (H["lifts"], H["stuck"], H["resumed"], H["lost"]) == (1, 1, 5, {"停着时": 1}), f"整串：三个去向各自算、再等权 {H['exact']}")
    ok({s: v["n"] for s, v in H["stages"].items() if v["n"]} == {"停满": 2, "抬手": 1, "移位": 2, "停着等": 1}, "整串按阶段分")
    return bad


def edges(root):
    """判据和十条预测的边界：含两端，按未舍入的点估计。"""
    bad = []
    ok, tiny = say(bad), Fraction(1, 10 ** 9)

    def judge(ca=0, cd=0, da=0, six=-6, others=0, before=150, chain=0, lifts=3, stuck=0, passed=True):
        exact = lambda v: [Fraction(v).numerator, 100 * Fraction(v).denominator]
        each = {k: {"exact": exact(six if k == 6 else others[k] if isinstance(others, dict) else others)} for k in range(11)}
        T = {"passed": passed, "pairs": {"C-A": {"exact": exact(ca), "each": each}, "C-D": {"exact": exact(cd)}, "D-A": {"exact": exact(da)}}, "before": {0: before}, "total": 1100}
        return {w: v == "成立" for w, _, _, v in bs.predictions(T, {"exact": exact(chain), "lifts": lifts, "stuck": stuck})}
    span = lambda who, name, a, b, **kw: ok([judge(**{name: v}, **kw)[who] for v in (Fraction(a), Fraction(b), Fraction(a) - tiny, Fraction(b) + tiny)] == [True, True, False, False], f"{who} 的边界：{name} 在 {a}～{b}")
    span("Claude 1", "ca", -3, "1/2")
    span("Claude 2", "cd", -3, 0)
    span("Claude 5", "chain", -5, 2)
    span("Astra 1", "ca", "-7/2", "-1/2")
    span("Astra 2", "cd", -3, "-1/2")
    span("Astra 2", "da", "-3/2", "3/2", cd=-1)
    span("Astra 5", "chain", -6, 1)
    ok(not judge(ca=-1, passed=False)["Claude 1"] and not judge(ca=-1, passed=False)["Astra 1"], "判据没过，第 1 条就不成立")
    ok([judge(six=v)["Claude 3"] for v in (-4, -4 + tiny)] == [True, False] and not judge(six=-6, others={k: -7 if k == 2 else 0 for k in range(11)})["Claude 3"] and judge(six=-6, others={k: -6 if k == 2 else 0 for k in range(11)})["Claude 3"], "Claude 3：最低（并列也算），而且 ≤ −4")
    low = lambda n: {k: -9 if k < n else 0 for k in range(11)}
    ok([judge(six=v)["Astra 3"] for v in (-5, -5 + tiny)] == [True, False] and [judge(others=low(n))["Astra 3"] for n in (2, 3)] == [True, False], "Astra 3：≤ −5，比它更低的不超过 2 条")
    ok([judge(before=v)["Claude 4"] for v in (110, 198, 109, 199)] == [True, True, False, False] and [judge(before=v)["Astra 4"] for v in (121, 187, 120, 188)] == [True, True, False, False], "第 4 条：占 1,100 的比例，含两端")
    ok(not judge(stuck=1)["Claude 5"] and not judge(stuck=1)["Astra 5"] and judge(lifts=0)["Claude 5"] and judge(lifts=0)["Astra 5"], "第 5 条：误锁一次就不成立；没有这类暂停，这半条不判")
    # 判据：区间下界严格高于 −5
    rows = [{"instr": k, "episode": e, "start": e % 50, "t": 1, "alive": True, "success": {"A": True, "C": e % 50 >= n, "D": True}} for n in (0,) for k in range(11) for e in range(100)]
    ok(bs.tests(rows)["passed"], "两支一样，判据该过")
    with mock.patch.object(bs, "contrast", lambda *a: {"ci": [-0.05, 0]}):
        ok(not bs.tests([])["passed"], "区间下界正好 −5：不过")
    with mock.patch.object(bs, "contrast", lambda *a: {"ci": [-0.05 + 1e-9, 0]}):
        ok(bs.tests([])["passed"], "区间下界比 −5 高一点：过")
    # 怎么读
    T = lambda passed, hi, six: {"passed": passed, "pairs": {"C-D": {"ci": [-0.1, hi]}, "C-A": {"each": {k: {"diff": six if k == 6 else -0.01} for k in range(11)}}}}
    S = lambda n, d: {"stages": {s: {"n": n if s == "停满" else 0, "diff": d if s == "停满" else None} for s in bs.STAGES}}
    first = lambda *a: [x[0] for x in bs.reading(*a)]
    ok([first(T(p, hi, 0), S(0, None))[0] for p, hi in ((True, 0.1), (False, -0.01), (False, 0.0))] == ["判据过", "判据没过，C − D 也掉", "判据没过，C − D 差不多"], "怎么读：前三行")
    ok("#6 又掉得最多" in first(T(True, 0, -0.02), S(0, None)) and "#6 又掉得最多" not in first(T(True, 0, 0.0), S(0, None)) and [len(first(T(True, 0, 0.0), S(n, d))) for n, d in ((10, -0.1), (9, -0.5), (10, -0.09))] == [2, 1, 1], "怎么读：后两行")
    return bad


CHECKS = (("停点和分母", stopping), ("新上层的钟", clocks), ("停着时没拿稳", losing), ("取消以后", dropping), ("随机的整串", chains), ("随机的基本指令", basics), ("记录改坏", spoiled), ("评分", scoring), ("判据和预测的边界", edges))


# ======================================================================
# 每条规矩故意弄错一次
# ======================================================================
def _swap(where, name, make):
    return lambda: mock.patch.object(where, name, make(getattr(where, name)))


def _absolute(real):
    """按绝对的步数数：停着的步也算。"""
    return lambda self, paused: real(self, False)


def _by_own(real):
    """停没停看是谁发的命令：拿起后停着等的那段，暂停了也当成没停。"""
    def act(self):
        cmd = real(self)
        if self.mode == PAUSED and not self.own:
            self.now["mode"] = RUN
        return cmd
    return act


def _by_event(real):
    """停没停看收到 paused、unpaused 的时刻：晚一步。"""
    def went(self, paused):
        real(self, bool(self.trace) and next((x["what"] for x in reversed(self.trace) if x["what"] in ("paused", "unpaused")), None) == "paused")
    return went


def _event(change):
    """on_event 换掉一种情形：change(上层, 事件) → 命令，或者 None = 照旧。"""
    def make(real):
        def on_event(self, ev):
            got = change(self, ev)
            return real(self, ev) if got is None else got
        return on_event
    return make


def _from_picked(self, ev):
    if ev.kind == "picked" and self.cut is None:
        self.f = ev.step
        self.trace.append({"step": ev.step, "what": ev.kind, "text": ev.instruction, "info": ev.info})
        return CONTINUE


def _talks_back(self, ev):
    if ev.kind == "unpaused" and self.said is not None and self.end is None:
        return self._say(ev.step + 1, self.place)


def _quits_after_cancel(self, ev):
    if self.cut is not None and ev.kind == "handback":
        self.trace.append({"step": ev.step, "what": ev.kind, "text": ev.instruction, "info": ev.info})
        return self._finish("handback")


def _ignores_lost(self, ev):
    if ev.kind == "handback" and (ev.info or {}).get("window") == "paused" and self.cut is None:
        self.trace.append({"step": ev.step, "what": ev.kind, "text": ev.instruction, "info": ev.info})
        return CONTINUE


def _keeps_plans(real):
    """取消以后只记一笔，打算都留着。"""
    def drop(self):
        self.cut = len(self.live)
    return drop


def _keeps_talking(real):
    """取消以后，打算说的照说。"""
    def on_tick(self, step):
        if self.cut is not None and self.said is None and self.f is not None and self.since(self.f) >= self.wait:
            self.said = step
            return self._say(step, self.place)
        return real(self, step)
    return on_tick


def _late_reply(real):
    """喊停那一步该说的话没有先说：停下以后才说。"""
    def on_tick(self, step):
        if self.said is None and self.f is not None and self.since(self.f) == self.wait and self.live[-1] and self.cut is None and not getattr(self, "skipped", False):
            self.skipped = True
            return CONTINUE
        return real(self, step)
    return on_tick


def _tail_counts_all(real):
    def on_tick(self, step):
        if self.cut is None and self.end is not None and step >= self.end + self.tail:
            return self._finish("plan_complete")
        return real(self, step)
    return on_tick


def _basic(change):
    """接线拿到的清单改一处：change(task) → task。"""
    def make(real):
        return lambda scene, kit, task, *a, **kw: _named(real(scene, kit, change(task), *a, **kw), task)
    return make


def _named(res, task):
    return dict(res, arm=task["arm"], t=task["t"])


def _no_raise(real):
    """已经做成的也照停。"""
    def run(scene, kit, task, *a, **kw):
        try:
            return real(scene, kit, task, *a, **kw)
        except RuntimeError:
            return real(scene, kit, dict(task, arm="A"), *a, **kw)
    return run


def _alive_or(real):
    return lambda ended, t: ended is None or ended >= t


def _by_ten(real):
    """做没做成、进不进分母，看连续 10 步。"""
    def first_of(rec):
        n = np.flatnonzero(rec["count"] >= 10)
        return int(rec["task"][n[0]]) if len(n) else None
    return first_of


def _floor0(real):
    return lambda kind: {k: max(1, v - 1) for k, v in real(kind).items()}


def _pooled(real):
    """不等权：所有回合放在一起算。"""
    def contrast(rows, a, b, pick, instr=None):
        r = real(rows, a, b, pick, instr)
        return dict(r, diff=(r["won"] - r["lost"]) / r["n"], exact=[r["won"] - r["lost"], r["n"]])
    return contrast


def _everyone(real):
    """分母用全部回合。"""
    def contrast(rows, a, b, pick, instr=None):
        return real([dict(r, alive=True, success={"C": r["success"]["A"], "D": r["success"]["A"], **r["success"]}) for r in rows], a, b, pick, instr)
    return contrast


def _own_draws(real):
    """每个差各抽各的。"""
    def contrast(rows, a, b, pick, instr=None):
        return real(rows, a, b, np.random.default_rng([1, ord(a), ord(b)]).integers(0, bd.STARTS, pick.shape), instr)
    return contrast


def _fixed_denominator(real):
    """区间的分母不跟着重抽的起点重算。"""
    def contrast(rows, a, b, pick, instr=None):
        r = real(rows, a, b, pick, instr)
        draw = []
        for k in r["each"]:
            g = [x for x in rows if x["instr"] == k and x["alive"]]
            tot = np.bincount([x["start"] for x in g], [x["success"][a] - x["success"][b] for x in g], bd.STARTS)
            draw.append(tot[pick[:, k]].sum(1) / len(g))
        return dict(r, ci=[float(q) for q in np.quantile(np.mean(draw, axis=0), [0.025, 0.975])])
    return contrast


def _line(real):
    return lambda rows: dict(r := real(rows), passed=100 * r["pairs"]["C-A"]["ci"][0] >= bd.MARGIN)


def _hold_only_run(real):
    """继续时不查最后 10 步。"""
    return lambda self: True


def _double_lift(real):
    """抬手停过再继续，按当下的高度重新定目标。"""
    def relift(self):
        real(self)
        p = self.state["eef_pos"]
        self.hold = (p + np.array([0.0, 0.0, 0.06]), *self.hold[1:])
    return relift


def _short_lift(real):
    """抬手停过再继续，步数接着数。"""
    return lambda self: None


FAULTS = (                                                          # (弄错的规矩, 怎么弄错)
    ("钟：停着的步也算", (_swap(sb.LiveClock, "went", _absolute),)), ("钟：停没停看是谁发的命令", (_swap(Pausable, "act", _by_own),)), ("钟：停没停看收到那件事的时刻", (_swap(sb.LiveClock, "went", _by_event),)), ("钟：从报拿稳那步数起", (_swap(sb.LiveClock, "on_event", _event(_from_picked)),)),
    ("钟：收尾按绝对的步数", (_swap(sb.LiveClock, "on_tick", _tail_counts_all),)), ("上层收到继续又说一遍", (_swap(sb.LiveClock, "on_event", _event(_talks_back)),)), ("喊停那一步该说的话没有先说", (_swap(sb.LiveClock, "on_tick", _late_reply),)), ("停着时没拿稳，不当步结束", (_swap(sb.LiveClock, "on_event", _event(_ignores_lost)),)),
    ("取消以后打算都留着", (_swap(sb.LiveClock, "drop", _keeps_plans), _swap(sb.LiveClock, "on_tick", _keeps_talking))), ("取消以后一交还就结束", (_swap(sb.LiveClock, "on_event", _event(_quits_after_cancel)),)), ("取消以后只看 99 步", (lambda: mock.patch.object(sb.LiveClock.__init__, "__defaults__", (99,)),)),
    ("整串只停 79 步", (_swap(sb, "HOLD", lambda real: 79),)), ("基本指令停了 79 步就继续", (_swap(sg, "HOLD", lambda real: 79),)), ("继续时不查最后 10 步", (_swap(Pausable, "_steady", _hold_only_run),)), ("抬手停过，目标重新定", (_swap(HoldMiddle, "relift", _double_lift),)), ("抬手停过，步数接着数", (_swap(HoldMiddle, "relift", _short_lift),)),
    ("A 也停", (_swap(sg, "run_basic", _basic(lambda t: dict(t, arm="C") if t["arm"] == "A" else t)),)), ("D 也停", (_swap(sg, "run_basic", _basic(lambda t: dict(t, arm="C"))),)), ("D 什么都没做", (_swap(sg, "run_basic", _basic(lambda t: dict(t, arm="A") if t["arm"] == "D" else t)),)), ("晚一步停", (_swap(sg, "run_basic", _basic(lambda t: dict(t, t=t["t"] + 1))),)),
    ("已经做成的也照停", (_swap(sg, "run_basic", _no_raise),)), ("停点少一步", (_swap(bd, "stops", _floor0),)), ("正好第 t 步做成的也进分母", (_swap(bd, "alive", _alive_or),)), ("做成和分母看连续 10 步", (_swap(bs, "first_of", _by_ten),)),
    ("不等权", (_swap(bs, "contrast", _pooled),)), ("分母用全部回合", (_swap(bs, "contrast", _everyone),)), ("每个差各抽各的", (_swap(bs, "contrast", _own_draws),)), ("区间的分母不重算", (_swap(bs, "contrast", _fixed_denominator),)), ("判据取等号", (_swap(bs, "tests", _line),)))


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
        plain.cache_clear()
        for name, f in CHECKS:
            try:
                bad = f(root, 8) if f is chains else f(root, 1) if f is basics else f(root)
            except Exception as e:                                  # 弄错以后跑到报错，也是查出来了
                bad = [f"报错 {type(e).__name__}：{e}"]
            if bad:
                out[name] = (len(bad), str(bad[0])[:200])
    plain.cache_clear()
    return out


def run_check(job):
    name, root = job
    return name, dict(CHECKS)[name](root)


SAY = {"停点和分母": "停点从重新生成的随机表另算；上限 N 由旧评估另算；三条指令 × 首次成立早一步、正好、晚一步、晚 40 步、从不：前两种不进分母，也停不了；A 不停，D 不停只重算，C 停第 t+1～t+80 步；成立过一步、没有连续 10 步的也算做成",
       "新上层的钟": "从第 1 步到最后一件报完成之前，每一步都停一次 80 步：说放哪儿离 f、收尾离最后一件，都是没停的 20 步，去掉停的那段和没停过一样；f + 9、f + 19 两个例子；正好该说话的那一步先说先接下再停；不停时和 WaitPlanner 逐位相同；停在最后一件报完成那一步：钟不走，喊继续时没有活，结束，本来就不在分母里",
       "停着时没拿稳": "放的路上停：连着 10 步不稳的当步交还；只有最后 10 步里不稳的，喊继续时交还，多停一步才收到；中途抖几步、抖在最后 10 步以前的照常继续；都算进分母、没做成。停着等的时候停：里面自己查出来的（头一窗、中途）也当步结束，不锁",
       "取消以后": f"{len(DROP_AT)} 个时刻，空着、没抓到、拿着碗、松过手、不知道都有；拿着碗的另试再查没拿稳：上层一句话都不说，走满 100 步，该锁的锁",
       "随机的整串": "120 个随机剧本，不停、停后继续、取消三支：真的执行器走出来的和照剧情另推的，每一步、每条命令、每件事都一样；九个阶段、两种没拿稳、七种结束、三种锁和没锁都走到",
       "随机的基本指令": "33 个随机剧本，三支互相核对没有问题", "记录改坏": "整串 34 种、基本指令 18 种，每种都查得出", "评分": "配对差、区间、McNemar、阶段小计和另写的算法相同", "判据和预测的边界": "判据的线、十条预测的每个端点、怎么读的每一行"}


def items(tmp, jobs=None):
    """→ [(名称, 过不过, 看到了什么)]。"""
    root = str(tmp)
    with Pool(jobs or min(14, os.cpu_count()), initializer=syn._threads) as pool:
        a, b = pool.imap_unordered(run_check, [(c, root) for c, _ in CHECKS], chunksize=1), pool.imap(caught, [(i, root) for i in range(len(FAULTS))], chunksize=1)
        checks, faults = dict(a), list(b)
    out = [(name, not checks[name], f"{SAY[name]}。有问题的 {len(checks[name])} 个 {checks[name][:2] or ''}") for name, _ in CHECKS]
    missed = [FAULTS[i][0] for i, x in enumerate(faults) if not x]
    out.append(("每条规矩故意弄错一次，都查得出", not missed, f"{len(FAULTS)} 种，没查出的 {len(missed)} 种 {missed or ''}。各由哪条查出：" + "；".join(f"{FAULTS[i][0]} → {'、'.join(x) or '没有'}" for i, x in enumerate(faults))))
    return out


# ======================================================================
# 假批次
# ======================================================================
def chain_world(k, e):
    """按 (去向, 编号) 编的整串剧本：什么时候抓到、张爪、放好、炉子开没开，停着的时候会不会掉、抖，停过以后还做不做得成。都是轨迹的函数，所以几支到停点为止相同。"""
    r = np.random.default_rng([272, k, e])
    f, never = int(r.integers(12, 40)), r.random() < 0.04
    place = f + 25 + int(r.integers(5, 60)) if r.random() < 0.95 else NEVER
    lit = place + 80 + int(r.integers(5, 120)) if r.random() < 0.95 else NEVER
    opens, turn = place + int(r.integers(-6, 9)), NEVER if r.random() < 0.4 else place + 80 + int(r.integers(5, 60))
    fate, at, worse = r.random(), int(r.integers(1, 81 if r.random() < 0.5 else 12)), r.random() < 0.25      # 停着时：掉了、抖一步、没事；停过以后再也做不成
    drop = f + int(r.integers(1, 40)) if r.random() < 0.12 else NEVER      # 没停也会掉：头一窗、中途、末一窗
    back = drop + int(r.integers(1, 20))
    lid = (place + 10 + bs.REST, lambda t: 0.03) if r.random() < 0.06 else None
    grip = lambda t: -1.0 if never else 1.0 if f - 4 <= t < min(opens, place + 9) or t >= turn else -1.0
    w = None
    done = lambda t, a: t >= a and not (worse and w.paused)
    sc = base.Script(up=lambda t: 0.05 * (t >= f) * (0.2 if drop <= t < back else 1), grip=grip, preds={k: lambda t: done(t, place), 8: lambda t: done(t, lit)})
    w = Shaky(sc, lid, during=lambda j: (0.0, 0.01) if fate < 0.12 and j >= at or fate > 0.8 and j == at else (0.05, 0.01))
    return w


class Shaky(World):
    """停着时：手里有碗的才照 during 抖；paused：外面停过没有。"""
    paused = False

    def step(self, cmd):
        self.paused = self.paused or cmd[6] == 0
        return super().step(cmd)

    def _state(self):
        keep = self.during
        self.during = keep if self.sc.up(self.t) > 0.04 else None
        s = super()._state()
        self.during = keep
        return s


def fake_record(name, task):
    """清单里的一项 → 一个假记录。"""
    if name in ("a", "cd"):
        return play_basic(ps.fake_scene(task["instr"], task["episode"]), task)
    return play(task, world=chain_world(task["target"], task["episode"]))


def main():
    with tempfile.TemporaryDirectory() as d:
        res = items(Path(d))
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"乙的合成检查 {len(res)} 项全过")


def constants():
    """另抄的那几个写死的数，和中间层、流程配置里的一样。"""
    x = FLOW["lift_off"]
    return ((bs.LIFT, bs.LIFT_MIN, bs.GRIP_MIN, bs.WINDOW, bs.REST, bs.SEED_STEP) == (pickwait.LIFT, pickwait.LIFT_MIN, pickwait.GRIP_MIN, pickwait.WINDOW, pickwait.REST, pickwait.SEED_STEP) and list(bs.MOST.values()) == [pickwait.LIMITS[k] for k in ("pick", "place", "other")]
            and (bs.UP, bs.LEAST, bs.UP_STEPS) == (x.up, x.least, x.steps) and (rt.SPEED, bs.CHUNK, bs.TEN) == (0.05, pa.CHUNK, pa.DONE_HOLD))


if __name__ == "__main__":
    assert constants()
    main()
