"""新入口 · 乙的核对（docs/gen2/new_entry.md 第 11 节和"乙"那一节）。只用 numpy，离线读记录，不载入中间层。

same_check   重放的一个回合和旧记录：先比总长，再逐位比旧记录有的每一列、采样前的历史、随机流；报的事、锁、清单意思相同。许不同的写死在这里
cut_check    插话的一个回合和没插的：每步逐位相同，只多一次拒绝
typed_check  真的打字走一遍：三轮都各有一次从头走完，每轮最多 3 次；没走完的一样核。每句话都有回话、意思对；停、取消最多隔一步生效，之后只有停住的命令；没有一句丢掉或者做两遍
"""
import json

import numpy as np

from cerebel.evaluation import entry_b_script as es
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


def tries_of(session, script=es.SCRIPT):
    """每次走的是剧本的第几轮、第几次、走完没有、为什么重来 → ([(轮, 次, 走完没有, 为什么)], 问题)。
    走完的：说的话和剧本那一轮一字不差。没走完的：说到剧本里的某一句，听到没做成，说"重来"，同一轮从头再打；每轮最多 TRIES 次。"""
    out, bad, part, n = [], [], 0, 1
    for s in session:
        words = [h["text"] for h in s["heard"]]
        if part == len(script):
            return out, [*bad, f"三轮都走完了，还多走了一次：{words}"]
        full = [x[2] for x in script[part]]
        if words == full:
            out.append((part + 1, n, True, None))
            part, n = part + 1, 1
            continue
        k = len(words) - 1
        last = s["heard"][-2] if k > 0 else None
        why = None if last is None else next((t["text"] for t in s["told"] if t["t"] >= last["t"] and any(f in t["text"] for f in es.FAILS)), None)
        if k < 1 or words[:-1] != full[:k] or words[-1] != es.AGAIN or why is None:
            bad.append(f"第 {part + 1} 轮第 {n} 次：说的 {words}，不是走完，也不是听到没做成才重来（{why}）")
        out.append((part + 1, n, False, why))
        n += 1
        if n > es.TRIES + 1:
            bad.append(f"第 {part + 1} 轮打了 {n - 1} 次，最多 {es.TRIES} 次")
    if part < len(script) or any(sum(x[0] == p and not x[2] for x in out) >= es.TRIES for p in range(1, len(script) + 1)):
        bad.append(f"三轮没有都从头走完：{out}")
    return out, bad


def typed_check(session, rounds, script=es.SCRIPT):
    """session：每次一行 {round, seed, heard, told, commands, events, layer, steps, finish}；rounds：每次逐步的 {cmd, mode, own, held, eef_pos, eef_quat, phase}。没走完的那几次一样核。
    → ([每句话一行], 每次走的是哪一轮（见 tries_of）, 问题)。"""
    bad, rows = [], []
    ok = lambda cond, what: None if cond else bad.append(what)
    ok(len(session) == len(rounds) > 0, f"走了 {len(session)} 次，逐步记录 {len(rounds)} 份")
    ok([s["finish"] for s in session] == ["重来"] * (len(session) - 1) + ["退出"], f"每次怎么结束 {[s['finish'] for s in session]}")
    ok([s["seed"] - session[0]["seed"] for s in session] == [1000 * i for i in range(len(session))], f"种子 {[s['seed'] for s in session]}")
    tries, more = tries_of(session, script)
    bad += more
    if bad:
        return rows, tries, bad
    heard = [h for s in session for h in s["heard"]]
    told = [t for s in session for t in s["told"]]
    ok([h["i"] for h in heard] == list(range(len(heard))), "有的话丢了或者重了")
    if bad:
        return rows, tries, bad
    for s, (part, n, whole, _) in zip(session, tries):
        for j, h in enumerate(s["heard"]):
            again = not whole and j == len(s["heard"]) - 1
            word, due = h["text"], [("bye", "重来")] if again else script[part - 1][j][3]
            nxt = next((x["t"] for x in heard if x["i"] == h["i"] + 1), float("inf"))      # 下一句之前的回话，和写明回这一句的
            got = [t for t in told if t["word"] == h["i"] or t["word"] is None and h["t"] <= t["t"] < nxt]
            mine, met = [t["text"] for t in got], [any(t["kind"] == kind and text in t["text"] for t in got) for kind, text in due]
            if not whole and j == len(s["heard"]) - 2:              # 没做成的那一句：接是接了的，后面该有的换成了没做成
                ok(met[0] and met == sorted(met, reverse=True) and not all(met) and any(f in t["text"] for t in got for f in es.FAILS), f"“{word}”没做成，回的是 {mine}")
            else:
                ok(all(met), f"“{word}”该回 {[x for x, y in zip(due, met) if not y]}，回的是 {mine}")
            ok(any(t["word"] == h["i"] for t in told), f"“{word}”没有回话")
            rows.append({"round": h["round"], "part": part, "try": n, "word": word, "step": h["step"], "told": [[t["step"], t["kind"], t["text"]] for t in got]})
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
    return rows, tries, bad + ([] if waits and max(waits) <= 1 else [f"停、取消隔了 {waits} 步"])


def twin(rec, old):
    """和上一遍的同一个记录比：每一列逐位相同，记的事也相同，只差提交号、用时、进程号 → 问题。"""
    a, b, skip = rec["meta"], old["meta"], ("git_commit", "seconds", "pid")
    d = [k for k in sorted(set(rec) | set(old)) if k != "meta" and (k not in rec or k not in old or rec[k].dtype != old[k].dtype or rec[k].shape != old[k].shape or rec[k].tobytes() != old[k].tobytes())]
    return [f"和上一遍不同的 {(d + e)[:4]}" for e in [[k for k in sorted(set(a) | set(b)) if k not in skip and a.get(k) != b.get(k)]] if d or e]


# ======================================================================
# 真的开脚本按 Ctrl+C
# ======================================================================
STRIKES = {"a": "备餐，手在动的时候按一次，录像", "b": "备餐，按一次，紧跟着说停", "c": "备餐、重来，看到“好，重来”就按"}


def frames(path):
    """录像读得出几帧。"""
    import cv2
    v, n = cv2.VideoCapture(str(path)), 0
    while v.read()[0]:
        n += 1
    v.release()
    return n


def met(which, session):
    """要造的那种先后撞到了没有。只有 b 要撞：先登记退出，再听到停，停住了，最后才"好，退出"。"""
    if which != "b" or not session:
        return True
    s = session[-1]
    at = lambda text: next((t["n"] for t in s["told"] if t["text"] == text), -1)
    return [h["text"] for h in s["heard"]] == ["备餐", "退出", "停"] and 0 < at("好，这就停") < at("停住了") < at("好，退出")


def strike_check(which, out, lines, code):
    """一次：自己正常结束，没有硬断；每一轮恰好一行，最后一轮写的是退出；逐步记录的行数、录像的帧数等于步数；听到的每句都有回话（按全局的词号跨轮查）。→ (几件事实, 问题)。做没做成不看。"""
    from pathlib import Path
    out, bad = Path(out), []
    ok = lambda cond, what: None if cond else bad.append(f"{which}：{what}")
    ok(code == 0 and lines and lines[-1].startswith("结束，记录在"), f"没有自己正常结束：返回 {code}，{lines[-2:]}")
    ok(not any("硬断了" in x for x in lines), "硬断了")
    if not (out / "session.jsonl").exists():
        return {}, [*bad, f"{which}：没有 session.jsonl"]
    try:
        S, R = load_session(out)
    except (OSError, ValueError) as e:
        return {}, [*bad, f"{which}：记录读不出来 {type(e).__name__}"]
    want = ["重来", "退出"] if which == "c" else ["退出"]
    ok([s["round"] for s in S] == list(range(1, len(want) + 1)) and [s["finish"] for s in S] == want, f"每一轮 {[(s['round'], s['finish']) for s in S]}")
    for s, r in zip(S, R):
        ok(set(map(len, r.values())) == {s["steps"]} if r else s["steps"] == 0, f"第 {s['round']} 轮逐步记录 {set(map(len, r.values()))} 行，走了 {s['steps']} 步")
    heard, told = [h for s in S for h in s["heard"]], [t for s in S for t in s["told"]]
    lone = [h["text"] for h in heard if not any(t["word"] == h["i"] for t in told)]
    ok(not lone and [h["i"] for h in heard] == list(range(len(heard))) and [t["n"] for t in told] == list(range(len(told))), f"有话没有回话 {lone}，或者记录里丢了")
    texts, said = [h["text"] for h in heard], {"a": ["备餐", "退出"], "b": ["备餐", "退出", "停"], "c": ["备餐", "重来", "退出"]}[which]
    ok(texts == said and told[-1]["text"] == "好，退出", f"听到的 {texts}，最后回 {told[-1]['text'] if told else None}")
    if which == "a":
        n = frames(out / "videos/round1.mp4")
        ok(n == S[0]["steps"], f"录像 {n} 帧，走了 {S[0]['steps']} 步")
        ok(S[0]["steps"] > 5 and bool(np.abs(R[0]["cmd"][-5:, :6]).max() > 0) and R[0]["mode"][-1] == "run", "按的时候手没有在动")
    if which == "b":
        ok(met("b", S) and [e["kind"] for e in S[0]["layer"]].count("paused") == 1, f"没有撞到要造的先后：{texts}，{[t['text'] for t in told]}")
    if which == "c":
        ok(S[-1]["steps"] == 0, f"第二轮走了 {S[-1]['steps']} 步")
    return {"听到": texts, "回话": [t["text"] for t in told], "每轮几步": [s["steps"] for s in S], "提交": sorted({s["git_commit"] for s in S}), "没有提交的改动": any(s["git_dirty"] for s in S)}, bad


def unplaced(rec, switched, k):
    """换过去以后碗是怎么没放成的 → 几件事实（只描述）。switched：换过去的那一步。k：去向（9 = 盘子）。"""
    m, T, g, P = rec["meta"], len(rec["action_cmd"]), rec["action_cmd"][:, 6], rec["state_eef_pos"]
    of = lambda name: rec["state_obj_pos"][:, m["state_objects"].index(name)]
    b, p, w = of("akita_black_bowl_1"), of("plate_1"), rec["state_gripper_qpos"][:, 0] - rec["state_gripper_qpos"][:, 1]
    out = next((e["step"] for e in m["events"] if e["kind"] == "handback"), T)      # 超时的那一步
    opened = next((i + 1 for i in range(switched, out) if g[i] < 0), None)
    hit = np.isin(rec["contact_class"].astype(str), ["finger_l", "finger_r", "palm"])
    touch = [i + 1 for i in np.flatnonzero((rec["contact_mask"][:, hit] != 0).any(1))]      # 手碰着碗的是第几步
    ends = (rec["contact_mask"][:, rec["contact_class"].astype(str) == "plate_1"] >> np.uint32(m["substeps"] - 1) & 1).any(1)      # 每步走完时碗和盘子碰没碰着
    at = lambda i: f"碗离盘子中心水平 {100 * np.linalg.norm(b[i, :2] - p[i, :2]):.1f} 厘米，比盘子高 {100 * (b[i, 2] - p[i, 2]):.1f} 厘米"
    flat = lambda i: float(np.linalg.norm(b[i, :2] - p[i, :2]))
    near = min(range(opened or switched, out + 1), key=flat)
    on = min((i for i in range(switched + 1, out + 1) if ends[i - 1] and b[i, 2] >= p[i, 2]), key=flat, default=None)
    before, later = [i for i in touch if i <= (opened or switched)], [i for i in touch if (opened or switched) < i <= out]
    shut = next((i + 1 for i in range(opened or out, out) if g[i] > 0), None)
    return {"换过去的那一步": f"第 {switched} 步，碗在手里，两指开度 {1e3 * w[switched]:.1f} 毫米；{at(switched)}", "首次发张爪命令": "没有发过" if opened is None else f"第 {opened} 步（换过去以后第 {opened - switched} 步），不是落碗的瞬间；{at(opened)}" + (f"。第 {shut} 步又发了合爪" if shut else ""), "张爪以后 20 步": "—" if opened is None else at(min(opened + 20, out)),
            "手碰碗": f"这以前最后一次是第 {before[-1] if before else '—'} 步；之后第 {later[0] if later else '—'} 步又碰上，到超时一共 {len(later)} 步", "碗和盘子有接触、又不低于盘子的时候": "没有过" if on is None else f"中心最近 {1e3 * flat(on):.2f} 毫米（第 {on} 步走完时），谓词要 30 毫米以内", "离得最近的一刻": f"第 {near} 步，{at(near)}", "超时的那一步，碗在哪儿": f"第 {out} 步，{at(out)}；比一开始高 {100 * (b[out, 2] - b[0, 2]):.1f} 厘米；手心离碗 {100 * np.linalg.norm(P[out] - b[out]):.1f} 厘米",
            "谓词成立过没有": f"{'成立过' if rec[f'pred{k}'][switched: out].any() else '没有'}（要碗和盘子接触，中心水平差 3 厘米以内）"}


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
