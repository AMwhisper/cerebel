"""新入口 · 乙的核对（docs/gen2/new_entry.md 第 11 节和"乙"那一节）。只用 numpy，离线读记录，不载入中间层。

same_check   重放的一个回合和旧记录：先比总长，再逐位比旧记录有的每一列、采样前的历史、随机流；报的事、锁、清单意思相同。许不同的写死在这里
cut_check    插话的一个回合和没插的：每步逐位相同，只多一次拒绝
typed_check  真的打字走一遍：每句话都有回话、意思对；停、取消最多隔一步生效，之后只有停住的命令；没有一句丢掉或者做两遍
"""
import json

import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation.stopgo_stats import held_command

PUT = {"put the bowl on the stove", "put the bowl on top of the cabinet", "put the bowl on the plate"}
FIRE, PICK = "turn on the stove", "拿起碗"
NEW_COLS = {"hand", "pause"}                                        # 照卡片的旧记录没有这两列
CHECKED = ("step", "dist", "ang_deg")                               # 起始区域检查：晚 20 步，这几个数不同
FULL = "手里有碗，只能说放到哪儿，或者先停、取消"


def _drop(info, keys=CHECKED):
    return None if info is None else {k: v for k, v in info.items() if k not in keys}


def events_of(m, key, lifting):
    """报的事，去掉许不同的：多报的"退开了"；移位走完那件里抄的起始区域检查；抬手时停的，停和继续说的是哪句（lifting = 停下的步，没有为空）。"""
    out = []
    for e in m[key] or ():
        kind = e.get("kind", e.get("what"))
        if kind == "clear":
            continue
        e = {k: v for k, v in e.items() if k not in ("retries",)}
        if kind == "reposition":
            e["info"] = _drop(e.get("info"))
        if lifting is not None and (kind, e["step"]) in lifting:
            e = {**e, "instruction": None, "text": None, "info": {k: v for k, v in e["info"].items() if k != "doing"}}
        out.append(e)
    return out


def same_check(new, old, group):
    """→ (步数, 有几步 stage 不同, 问题)。"""
    m, o, T, bad = new["meta"], old["meta"], len(new["action_cmd"]), []
    ok = lambda cond, what: None if cond else bad.append(what)
    ok(T == len(old["action_cmd"]), f"总长 {T}，旧的 {len(old['action_cmd'])}")
    ok(set(old) <= set(new) and set(new) - set(old) <= (NEW_COLS if group == "card" else set()), f"列 {sorted(set(new) ^ set(old))}")
    if bad:
        return T, 0, bad
    d = [k for k in old if k not in ("meta", "stage") and not k.startswith("contact") and not hs.same(new[k], old[k])] + ([] if hs.contacts(new, T) == hs.contacts(old, T) else ["接触"])
    ok(not d, f"不同的列 {d}")
    # stage：只许从停满到退开那一段（连抬手里停的那些步）少 1：算在刚放好的那件里，不算下一件。平常是 2 变 1，换过的那批放是第 2 件，是 3 变 2
    a, b = np.asarray(new["stage"]).astype(int), np.asarray(old["stage"]).astype(int)
    s = next((e["step"] for e in m["marks"] if e["kind"] == "ready"), None)
    c = next((e["step"] for e in m["marks"] if e["kind"] == "clear"), T)
    want = np.zeros(T, bool)
    if s is not None:
        want[s:c] = True
    ok(((a != b) == want).all() and (a[want] == b[want] - 1).all(), f"stage 不同的步 {(np.flatnonzero(a != b)[[0, -1]] + 1).tolist() if (a != b).any() else '没有'}，只许第 {None if s is None else s + 1}～{c} 步")
    # 采样前的历史、随机流，抬手，锁
    ok(m["samples"] == o["samples"], "采样的步、采样前的历史或者随机流")
    ok(m["lifts"] == o["lifts"] and m["f"] == o["f"] and m["z0"] == o["z0"] and m["control"] == o["control"], "抬手、抓到的步或者限幅的统计")
    ok("lock" not in o or m["lock"] == o["lock"], f"锁 {m['lock']}，旧的 {o.get('lock')}")
    A, B = m["start_checks"], o["start_checks"]
    ok(len(A) == len(B) and all(_drop(x) == _drop(y) and x["step"] - y["step"] == (0 if s is None else c - s) for x, y in zip(A, B)), f"起始区域的检查 {[x['step'] for x in A]}，旧的 {[x['step'] for x in B]}")
    # 报的事
    clear, away = [e for e in m["events"] if e["kind"] == "clear"], bool(o["lifts"]) and (o["lifts"][0]["rise"] or 0) >= 0.05
    ok(len(clear) == away and all(e["step"] == c and e["instruction"] in PUT for e in clear), f"退开了 {clear}")
    lift = [e for e in o.get("layer", ()) if e["kind"] == "paused" and e["info"]["phase"] == "lift"]
    at = None if not lift else {("paused", lift[0]["step"])} | {("unpaused", e["step"]) for e in o["layer"] if e["kind"] == "unpaused"}
    if lift:                                                        # 抬手时停的：说的是刚放好的那句，不再是开炉子
        new_, old_ = ([(e["kind"], e["text"]) for e in x["layer"] if (e["kind"], e["step"]) in at] for x in (m, o))
        ok(all(t in PUT for _, t in new_) and all(t == FIRE for _, t in old_) and [k for k, _ in new_] == [k for k, _ in old_], f"抬手时停的，说的是 {new_}，旧的 {old_}")
    for key in ("events", "marks", *(("layer",) if "layer" in o else ())):
        ok(events_of(m, key, at) == events_of(o, key, at), f"{key} 除了许不同的，还有不同")
    if "issued" in o:                                               # 照卡片的：下给中间层的话、卡片的日志、口令和卡片的内容
        ok(m["issued"] == o["issued"] and m["memory"] == o["memory"], f"下达的 {m['issued']}，旧的 {o['issued']}")
        log = lambda xs: [{k: _drop(v) if k == "info" else v for k, v in x.items()} for x in xs if x["what"] != "clear"]
        ok(log(m["card_log"]) == log(o["card_log"]), "卡片的日志")
    say = [(c["step"], c["instruction"]) for c in m["commands"] if c["kind"] == "instruct"]
    ok(say == [(c["step"], c["instruction"]) for c in o["commands"] if c["kind"] == "instruct"], f"下达的话 {say}")
    bad += relay_check(m, group)
    return T, int((a != b).sum()), bad


def relay_check(m, group):
    """传话这边：每句话都有回话，没有听不懂、没有不接的；停过再继续、还没答的，多问一次，票号往上加。"""
    bad, told = [], m["told"]
    ok = lambda cond, what: None if cond else bad.append(what)
    ok(all(any(t["word"] == h["i"] for t in told) for h in m["heard"]), "有的话没有回话")
    ok(not [t for t in told if t["kind"] in ("unknown", "no", "whole", "void", "stale", "nothing", "hint")], f"不该有的回话 {[t['text'] for t in told if t['kind'] in ('unknown', 'no', 'whole', 'void', 'stale', 'nothing', 'hint')]}")
    layer = {e["kind"]: e for e in m["layer"]}
    waiting = "unpaused" in layer and layer["paused"]["info"]["phase"] == "wait"      # 停在拿起后停着等的那段：继续以后再问
    asked, picked = sum(t["kind"] == "ask" for t in told), any(e["kind"] == "picked" for e in m["marks"])
    early = waiting and any(t["kind"] == "ask_later" for t in told)
    ok(asked == picked + (waiting and not early), f"问了 {asked} 次，拿稳过 {picked}，停在等的时候 {waiting}")
    return bad


def cut_check(new, base, t):
    """插话的和没插的 → (步数, 插在第几步, 问题)。t：时刻表的那句 (步, 话)。"""
    m, o, T, bad = new["meta"], base["meta"], len(new["action_cmd"]), []
    ok = lambda cond, what: None if cond else bad.append(what)
    step, word, whole = t
    ok(T == len(base["action_cmd"]) and set(new) == set(base), "总长或者列不同")
    if bad:
        return T, step, bad
    d = [k for k in base if k != "meta" and not hs.same(new[k], base[k])]
    ok(not d, f"不同的列 {d}")
    same = ("samples", "marks", "lifts", "lock", "f", "z0", "control", "start_checks", "issued", "card_log", "steps", "finish")
    ok(all(m[k] == o[k] for k in same), f"不同的 {[k for k in same if m[k] != o[k]]}")
    for key, name in (("events", "instruction"), ("layer", "text")):
        more = [e for e in m[key] if e not in o[key]]
        ok(len(m[key]) == len(o[key]) + 1 and len(more) == 1 and (more[0]["step"], more[0]["kind"], more[0][name]) == (step, "refused", whole) and (more[0]["info"]["why"], more[0]["info"]["asked"], more[0]["info"]["text"]) == ("hand_full", "instruct", FULL) and [e for e in m[key] if e != more[0]] == o[key], f"{key} 该只多一次拒绝，多了 {more}")
    ok([c for c in m["commands"] if (c["step"], c["instruction"]) != (step, whole)] == o["commands"] and len(m["commands"]) == len(o["commands"]) + 1, "说的话该只多这一句")
    i = next((h["i"] for h in m["heard"] if h["text"] == word and h["step"] == step), None)
    ok([t["kind"] for t in m["told"] if t["word"] == i] == ["no"] and len(m["heard"]) == len(o["heard"]) + 1, f"插的那句的回话 {[t for t in m['told'] if t['word'] == i]}")
    strip = lambda x: [(t["step"], t["kind"], t["text"]) for t in x["told"] if t["word"] != i or x is o]
    ok(strip(m) == strip(o), "别的回话不一样")
    return T, step, bad


# ======================================================================
# 真的打字走一遍
# ======================================================================
STOPS = {"停": "paused", "取消": "cancelled"}


def reply_kinds(told, i):
    return [t["kind"] for t in told if t["word"] == i]


def typed_check(session, rounds, script):
    """session：每轮一行 {round, seed, heard, told, commands, events, layer, steps, finish}；rounds：每轮逐步的 {cmd, mode, own, held, eef_pos, eef_quat, phase}；script：剧本（第几轮 → [[话, 该有的回话 (哪种, 含什么字)…]]）。
    → ([每句话一行], 问题)。"""
    bad, rows = [], []
    ok = lambda cond, what: None if cond else bad.append(what)
    ok(len(session) == len(rounds) == len(script), f"走了 {len(session)} 轮，剧本 {len(script)} 轮")
    ok([s["finish"] for s in session] == ["重来"] * (len(script) - 1) + ["退出"], f"每轮怎么结束 {[s['finish'] for s in session]}")
    ok([s["seed"] - session[0]["seed"] for s in session] == [1000 * i for i in range(len(session))], f"种子 {[s['seed'] for s in session]}")
    if bad:
        return rows, bad
    heard = [h for s in session for h in s["heard"]]
    told = [t for s in session for t in s["told"]]
    want = [w for part in script for w in part]
    ok([h["text"] for h in heard] == [w[0] for w in want], f"听到的 {[h['text'] for h in heard]}")
    ok([h["i"] for h in heard] == list(range(len(heard))), "有的话丢了或者重了")
    if bad:
        return rows, bad
    for h, (word, *due) in zip(heard, want):
        nxt = next((x["t"] for x in heard if x["i"] == h["i"] + 1), float("inf"))      # 下一句之前的回话，和写明回这一句的
        got = [t for t in told if t["word"] == h["i"] or t["word"] is None and h["t"] <= t["t"] < nxt]
        mine = [t["text"] for t in got]
        for kind, text in due:
            ok(any(t["kind"] == kind and text in t["text"] for t in got), f"“{word}”该回 {kind}“{text}”，回的是 {mine}")
        ok(any(t["word"] == h["i"] for t in told), f"“{word}”没有回话")
        rows.append({"round": h["round"], "word": word, "step": h["step"], "told": [[t["step"], t["kind"], t["text"]] for t in got]})
    # 停、取消：说的时候已经走完 k 步，最多再走一步不受管，从第 k + 2 步起只有停住的命令，直到接着做、换了，或者接了新活
    waits = []
    for s, r in zip(session, rounds):
        T, mode, cmd, P, Q = len(r["cmd"]), r["mode"], r["cmd"], r["eef_pos"], r["eef_quat"]
        ok(T == s["steps"], f"第 {s['round']} 轮逐步记录 {T} 步，走了 {s['steps']} 步")
        free = sorted([e["step"] for e in s["events"] if e["kind"] == "unpaused"] + [c["step"] for c in s["commands"] if c["kind"] == "instruct" and not any(e["kind"] in ("refused", "handback") and e["step"] == c["step"] for e in s["events"])])
        for h in s["heard"]:
            kind = STOPS.get(h["text"])
            if kind is None:
                continue
            k = h["step"]
            e = next((e for e in s["events"] if e["kind"] == kind and e["step"] >= k), None)
            ok(e is not None and e["step"] <= k + 1, f"第 {s['round']} 轮第 {k} 步说{h['text']}，生效在 {None if e is None else e['step']}")
            if e is None:
                continue
            a, b = e["step"], next((x for x in free if x > e["step"]), T)      # 停住的是第 a+1～b 步
            waits.append(a - k)
            seg = range(a, b)
            ok(all(m != "run" for m in mode[a:b]), f"第 {s['round']} 轮第 {k} 步说{h['text']}，第 {a + 1}～{b} 步里有没停住的")
            outer = [i for i in seg if r["own"][i]]                 # 由外面停住：爪子 0，朝锁住的位姿纠正
            lock = lambda i: next(j for j in range(i, -1, -1) if j == 0 or not r["own"][j - 1] or mode[j - 1] == "run")      # 从哪一步起一直这样停着（停了又取消的，锁的还是第一次的位姿）
            gap = max((float(np.abs(cmd[i] - held_command(P[lock(i)], Q[lock(i)], P[i], Q[i])).max()) for i in outer), default=0.0)
            ok(gap < 1e-6 and not cmd[outer, 6].any(), f"第 {s['round']} 轮第 {k} 步说{h['text']}，停住的命令和另算的差 {gap:.1e}")
            inner = [i for i in seg if not r["own"][i]]             # 拿起后停着等的那段：里面自己停住，合着爪
            ok(all(r["phase"][i] == "wait" and cmd[i, 6] == 1 for i in inner), f"第 {s['round']} 轮第 {k} 步说{h['text']}，有不是停住的命令")
    # 做了几遍：每句要做的，下达恰好一次
    for s in session:
        send = [t for t in s["told"] if t["kind"] == "ok"]
        done = [c for c in s["commands"] if c["kind"] == "instruct" and not any(e["kind"] in ("refused", "handback") and e["step"] == c["step"] for e in s["events"])]
        ok(len(send) == len(done) and len({t["word"] for t in send}) == len(send), f"第 {s['round']} 轮接了 {len(send)} 句，下达了 {len(done)} 次")
    return rows, bad + ([] if waits and max(waits) <= 1 else [f"停、取消隔了 {waits} 步"])


def load_session(path):
    from pathlib import Path
    path = Path(path)
    session = [json.loads(x) for x in open(path / "session.jsonl")]
    rounds = []
    for s in session:
        with np.load(path / f"round{s['round']}.npz") as z:
            rounds.append({k: z[k].astype(str) if z[k].dtype.kind == "U" else z[k] for k in z.files})
    return session, rounds


if __name__ == "__main__":
    from cerebel.evaluation import entry_b_synth
    entry_b_synth.main()
