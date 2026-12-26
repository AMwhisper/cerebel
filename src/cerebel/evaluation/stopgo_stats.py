"""停、继续、换、取消 · 甲和补一：核对记录（docs/gen2/stop_go.md）。只用 numpy，不载入中间层：该是什么样，都从命令、状态另算。
  compare      第 8 节第 2～4 条：新旧记录逐位比
  hand_states  每一步手的状态，照规矩 d 从实发的爪子命令和发生的事另推（和中间层里逐条命令更新的写法不同：这里一件一件活地看）
  swap_check   补一另加的 30 回合"换"：逐条核

逐位 = dtype、形状、字节都相同；接触按刚体名比。两边的列和记录信息的项要恰好一样，多出来的只能是说好的那几样（EXTRA）。
不比的只有来源：提交号、批次名、进程号、耗时、与哪个旧记录比。不报成功率。
"""
import copy

import numpy as np

from cerebel.evaluation import handoff_stats as hs

SOURCE = {"git_commit", "git_dirty", "batch", "seconds", "pid", "old"}
CONTACT = {"contact_bodies", "contact_class", "contact_mask"}
EXTRA = {"flow": (set(), set()), "memory": (set(), set()), "wrap": ({"pause"}, {"layer"}), "same": (set(), {"events", "layer"})}      # 批次 → 只有新记录有的（列，记录信息）
GROUPS = {"状态": lambda k: k.startswith("state_") or k == "flat", "动作": lambda k: k == "action_policy", "命令": lambda k: k == "action_cmd", "爪子内部目标": lambda k: k.startswith("gripper_action"), "采样的步": lambda k: k == "sampled"}


def compare(new, old, batch):
    """→ (比过的步数, 比过的列数, 比过的记录信息项数, 不同的项)。"""
    m, o, T, (cols, keys) = new["meta"], old["meta"], len(new["action_cmd"]), EXTRA[batch]
    a, b, x, y = set(new) - {"meta"}, set(old) - {"meta"}, set(m) - SOURCE, set(o) - SOURCE
    d = [f"只有一边有的列 {sorted((a - b) ^ cols | b - a)}"] if a - b != cols or b - a else []
    d += [f"只有一边有的记录信息 {sorted((x - y) ^ keys | y - x)}"] if x - y != keys or y - x else []
    d += [k for k in sorted((a & b) - CONTACT) if not hs.same(new[k], old[k])] + [f"meta.{k}" for k in sorted(x & y) if m[k] != o[k]]
    d += [] if hs.contacts(new, T) == hs.contacts(old, len(old["action_cmd"])) else ["接触"]
    if batch == "wrap" and (new["pause"].any() or m["layer"]):
        d.append("没有喊停，这一层却报了事，或者停过")
    return T, len((a & b) - CONTACT) + 1, len(x & y), d


HANDS = ("empty", "maybe", "caught", "loose", "unknown")             # 手的状态；记录里存下标
CODE = {1: 1, 5: 2, 9: 3}                                           # 去向 → 记录里 instr 的编号（0 拿起、4 开炉子，−1 停住）
FIRE, LIFT, LIFT_MIN, GRIP_MIN, WINDOW, REST, UP, LEAST = 4, 0.03, 0.015, 0.002, 10, 60, 20, 0.05     # 照各专题写死的数另抄一份
PLACE_MAX, OTHER_MAX, TAIL, SEED_STEP = 240, 300, 20, 1_000_000
FULL_POS, FULL_ROT = 0.05, 0.5                                      # 一步命令满量程：米、弧度


def hand_states(grip, own, hold, begins, bowl, top, lift, done):
    """→ 第 1～T 步做完以后手的状态。
    grip 实发的爪子命令；own 这一步是不是外面那层发的（它发的不算）；hold 里面是不是停住；begins = [(在第几步之后接的, "pick" / "place" / "other")]；bowl、top 碗高、手高（T+1）；lift 抬的第几步；done 报做完的那些步。"""
    T, out, s0 = len(grip), [], "empty"
    shut, opened = ([s for s in range(1, T + 1) if not own[s - 1] and x * grip[s - 1] > 0] for x in (1, -1))
    first = lambda xs, a, b: next((x for x in xs if a < x <= b), None)
    for (b, kind), (e, _) in zip(begins, [*begins[1:], (T, None)]):
        c, o, d, turn = first(shut, b, e), first(opened, b, e), first(done, b, e), []
        full = s0 in ("maybe", "caught")
        if kind == "pick":
            if full and o is not None:                              # 手里可能有东西又去拿：第一次张爪算松手，之后再合是新的一轮
                turn += [(c, "maybe")] if c is not None and c < o else []
                turn, c = [*turn, (o, "loose")], first(shut, o, e)
            f = first([s for s in shut if not hold[s - 1] and bowl[s] - bowl[b] > LIFT], b, e)
            turn = [x for x in [*turn, (c, "maybe")] if x[0] is not None and (f is None or x[0] <= f)] + ([] if f is None else [(f, "caught")])
        elif kind == "place":
            if not full and s0 != "loose":                          # 没拿就放：先要合过
                turn, o = [(c, "maybe")] if c is not None else [], None if c is None else first(opened, c, e)
            turn += [(x, "loose") for x in (o, d) if x is not None]
        else:
            if full:
                turn = [(x, "loose") for x in (o, d) if x is not None]
            away = next((s for s in range(b + 1, e + 1) if lift[s - 1] == UP and top[s] - top[b] >= LEAST), None)
            if away is not None:                                    # 抬够高了：从这里起空着
                turn, c = [(away, "empty")], first(shut, away, e)
            if (away is not None or s0 == "empty") and c is not None:
                turn.append((c, "unknown"))
        turn.sort(key=lambda x: x[0])                               # 同一步里的先后照上面排的
        out += [next((k for t, k in reversed(turn) if t <= s), s0) for s in range(b + 1, e + 1)]
        s0 = out[-1] if out else s0
    return out


def held_command(p0, q0, p, q):
    """朝锁住的位姿纠正的命令：位置差、转动向量（世界系，两个朝向之间最短的那个），各按模长限到满量程。"""
    x, y, z, w = q0
    a, b, c, d = -q[0], -q[1], -q[2], q[3]                          # q 的逆
    v = np.array([w * a + x * d + y * c - z * b, w * b - x * c + y * d + z * a, w * c + x * b - y * a + z * d])
    r = w * d - x * a - y * b - z * c
    v, r = (v, r) if r >= 0 else (-v, -r)
    n = np.linalg.norm(v)
    turn = v * (2 * np.arctan2(n, r) / n if n > 1e-12 else 2.0)
    cap = lambda u, m: u if np.linalg.norm(u) <= m else u * m / np.linalg.norm(u)
    return np.r_[cap(p0 - p, FULL_POS) / FULL_POS, cap(turn, FULL_ROT) / FULL_ROT, 0.0]


def ten(ok, a, b):
    """第 a+1～b 步里，第一次连续 10 步成立的最后那步。"""
    n = 0
    for s in range(a + 1, b + 1):
        n = n + 1 if ok[s - 1] else 0
        if n == 10:
            return s
    return None


def swap_check(new, old, t, noise):
    """一个"换"的回合 → {"bad": ["第几样. 哪里不对"], 另有几件事实}。t：清单里的那一项；noise(种子) → 刚设成这个种子的随机流的摘要。都从命令、状态、事件另算。"""
    m, o, T, bad = new["meta"], old["meta"], len(new["action_cmd"]), []
    ok = lambda i, cond, what: None if cond else bad.append(f"{i}. {what}")
    stage, hold, phase, instr, sampled, lift, pause = (np.asarray(new[k]).astype(int) for k in ("stage", "hold", "phase", "instr", "sampled", "lift", "pause"))
    cmd, p, q, bowl, wide = new["action_cmd"], new["state_eef_pos"], new["state_eef_quat"], new["state_obj_pos"][:, 0, 2], new["state_gripper_qpos"][:, 0] - new["state_gripper_qpos"][:, 1]
    P = int(np.flatnonzero((old["stage"] == 1) & (old["hold"] == 0))[t["at"] - 1]) + 1      # 旧记录里放的第 at 个动作
    E, words, card = P + t["hold"], {1: ("put the bowl on the stove", "炉子"), 5: ("put the bowl on top of the cabinet", "柜顶"), 9: ("put the bowl on the plate", "盘子")}, bool(t["card"])
    want, was, said = words[t["to"]][0], words[t["target"]][0], words[t["to"]][card]
    # 1 停之前和旧记录逐位相同；停的那几步
    cols = [k for k in old if k != "meta" and k not in CONTACT and k not in hs.WHOLE_KEYS]
    ok(1, set(new) - set(old) == {"pause", "hand"} and set(old) <= set(new) and not [k for k in hs.WHOLE_KEYS if not hs.same(new[k], old[k])], "记录里有哪些列，或者整回合一份的那几样")
    diff = [k for k in cols if not hs.same(new[k][: P + (k in hs.STATE_KEYS)], old[k][: P + (k in hs.STATE_KEYS)])] + (["接触"] if hs.contacts(new, P) != hs.contacts(old, P) else [])
    before = lambda x, k: [y for y in x[k] if y["step"] <= P and y.get("kind") not in ("paused", "unpaused")]
    diff += [k for k in ("samples", "marks", "events") if before(m, k) != before(o, k)] + [k for k in ("seed", "start", "f", "z0", "carrier_text", "lift_off") if m[k] != o[k]]
    ok(1, not diff, f"停之前和旧记录不同：{diff}")
    L = m["layer"]
    go = len(L) == 2 and L[1]["kind"] == "unpaused"
    ok(1, (T > E or L[-1]["kind"] == "handback") and pause.tolist() == [i - P + 1 if P <= i < (E if go else T) else 0 for i in range(T)], f"该从第 {P + 1} 步停到第 {E} 步，记的是 {(np.flatnonzero(pause)[[0, -1]] + 1).tolist() if pause.any() else '没停'}")
    seg = range(P, min(E, T))
    far = max((np.abs(cmd[i] - held_command(p[P], q[P], p[i], q[i])).max() for i in seg), default=9)
    ok(1, far < 1e-6 and (cmd[P:E, 6] == 0).all(), f"停住的命令和另算的最多差 {far:.1e}")
    ok(1, (new["gripper_action"][P:E] == new["gripper_action"][P - 1]).all() and not sampled[P:E].any() and np.isnan(new["action_policy"][P:E]).all() and (hold[P:E] == 0).all(), "停的时候：内部目标动了，或者采样了")
    # 2 该接的接、该拒的拒
    firm = lambda s: bool(wide[s] >= GRIP_MIN and bowl[s] - bowl[0] > LIFT_MIN)
    grip = [firm(s) for s in range(P, min(E, T) + 1)]                # 停的那一刻，之后每步
    lost = next((s for s in range(WINDOW, len(grip)) if not any(grip[s - WINDOW + 1: s + 1])), None) if grip[0] else None
    due = "handback" if lost is not None else "unpaused" if grip[0] and all(grip[-WINDOW:]) else "refused"
    ok(2, [x["kind"] for x in L] == ["paused", due] and (L[0]["step"], L[0]["info"]["already"]) == (P, False) and L[1]["step"] == (P + lost if lost is not None else E), f"该{due}，这一层报的 {[(x['kind'], x['step']) for x in L]}")
    if go:
        x = L[1]["info"]
        ok(2, (L[1]["text"], x["switched"], x["steps"], x["voided"]) == (was, said, t["hold"], []), f"换的那件事 {x}")
    i = L[0]["info"]
    ok(2, (i["doing"], i["phase"], i["hand"], i["caught"], i["voided"]) == (was, "act", "maybe", True, []) and (i["skill"] is not None) == card, f"停下时报的 {i}")
    # 3 接了以后：下一步就采样，做的是新的那句，随机流重设
    D = ten(new[f"pred{t['to']}"], E, min(T, E + PLACE_MAX)) if go else None
    end = D or min(T, E + PLACE_MAX)
    if go:
        ok(3, (stage[E:end] == 2).all() and (instr[E:end] == CODE[t["to"]]).all() and (hold[E:end] == 0).all() and not (instr[P:] == CODE[t["target"]]).any(), "换过去以后做的不是新的那句，或者旧的那句又出来了")
        ok(3, np.flatnonzero(sampled[E:end]).tolist() == list(range(0, end - E, m["n_action_steps"])), "换过去以后采样的步")
        s = next((x for x in m["samples"] if x["step"] > P), None)
        ok(3, s is not None and (s["step"], s["instr"], s["noise"]) == (E + 1, CODE[t["to"]], noise(t["seed"] + 2 * SEED_STEP)), f"换过去以后第一次采样 {s}")
        ok(3, [x["step"] for x in m["samples"]] == (np.flatnonzero(sampled) + 1).tolist(), "采样的次数")
    # 4 没有张过爪，没有移位
    ok(4, not (cmd[P:E, 6] < 0).any() and (phase[P:end] == -1).all() and not [x for x in m["start_checks"] if P <= x["step"] < end], "停着时张过爪，或者放好以前移位了")
    # 5 每一步手的状态
    begins, kinds = [], {0: "pick", FIRE: "other"}
    for n in range(int(stage.max()) + 1):
        row = np.flatnonzero((stage == n) & (instr >= 0))
        at = np.flatnonzero((stage == n) & (pause == 0))
        begins.append((int(at[0]), kinds.get(int(instr[row[0]]), "place") if len(row) else "other"))
    derived = hand_states(cmd[:, 6], pause != 0, hold != 0, begins, bowl, p[:, 2], lift, [] if D is None else [D])
    got = [HANDS[k] for k in new["hand"]]
    ok(5, got == derived, f"手的状态，第 {next((s + 1 for s, (a, b) in enumerate(zip(got, derived)) if a != b), None)} 步起和另推的不同")
    # 6 后面照旧，报的事齐
    f = next((s for s in range(1, T + 1) if cmd[s - 1, 6] > 0 and bowl[s] - bowl[0] > LIFT), None)
    events, facts = [(f + WINDOW, "ask" if card else "picked"), (P, "paused")], {"R": None, "S": None}
    if due == "handback":
        events.append((P + lost, "handback"))
    elif not go:
        events.append((E, "refused"))
    else:
        events.append((E, "unpaused"))
        if D is None:
            events.append((E + PLACE_MAX, "handback"))
            ok(6, T == E + PLACE_MAX, "没放成，超时那一步就结束")
        else:
            rest, up = slice(D, D + REST), slice(D + REST, D + REST + UP)
            events += [] if card else [(D, "done"), (D + REST, "ready")]
            ok(6, T > D + REST + UP and (hold[rest] == -1).all() and (stage[rest] == 2).all() and (cmd[rest, 6] == -1).all() and (stage[D + REST:] == 3).all(), "放好以后停满 60 步，再接开炉子")
            ok(6, lift.tolist() == [i - up.start + 1 if up.start <= i < up.stop else 0 for i in range(T)] and (hold[up] == -1).all() and len(m["lifts"]) == 1 and abs(m["lifts"][0]["rise"] - (p[up.stop, 2] - p[up.start, 2])) < 1e-12, "抬手 20 步，只抬一次")
            if p[up.stop, 2] - p[up.start, 2] < LEAST:
                events.append((up.stop, "handback"))
            else:
                R = facts["R"] = next((s for s in range(up.stop, T) if phase[s] < 0), T)      # 移位的最后一步
                ok(6, R > up.stop and (phase[up.stop:R] >= 0).all() and (phase[R:] == -1).all(), "抬完移位，只移一次")
                S = facts["S"] = ten(new["pred_stove"], R, min(T, R + OTHER_MAX))
                last = S or R + OTHER_MAX
                ok(6, (instr[R:last] == FIRE).all() and sampled[R] == 1, "移完做的是开炉子")
                events += [] if card else [(R, "reposition")]
                events.append((S, "done") if S else (last, "handback"))
                ok(6, T == (S + TAIL if S else last) and (S is None or m["finish"] == "plan_complete"), f"做完再走 20 步结束：第 {T} 步，{m['finish']}")
    stalls = [(x["step"], "stalled") for x in m["marks"] if x["kind"] == "stalled"] if not card else []
    told = [(x["step"], x["kind"]) for x in m["events"]]
    ok(6, sorted(told) == sorted(events + stalls) and [s for s, _ in told] == sorted(s for s, _ in told), f"报的事 {told}，应为 {sorted(events + stalls)}")
    ok(6, [(x["step"], x["what"]) for x in m["trace"] if x["what"] != "say"] == told, "上层收到的和报的不一样")
    if card and go:
        x = m["events"][-1]["info"] or {}
        ok(6, [w for _, w in m["issued"]][:3] == ["拿起碗", was, want] and m["issued"][2][0] == E and x.get("place") == said and x.get("finished") == ([want] if D else []) + (["turn on the stove"] if facts["S"] else []) and m["memory_same"], f"卡片接着做：{m['issued']}，{x}")
    return {"bad": bad, "P": P, "steps": T, "went": due, "firm": sum(grip[-WINDOW:]), "placed": D, "stay": bool(new[f"pred{t['to']}"][-1]), "lifted": bool(m["lifts"]), "moved": facts["R"], "lit": facts["S"], "finish": m["finish"], "opened": int(next((s for s in range(E + 1, end + 1) if cmd[s - 1, 6] < 0), 0) - E) if go else None}


def spoiled(rec, g, batch):
    """故意改坏一处 → (改坏的记录, 改了哪里)。数组改一个元素的最低一位；记录信息改一项（same 里只有新记录才有的事件不算，那本来就许不同）。"""
    info = sorted(set(rec["meta"]) - SOURCE - (EXTRA[batch][1] if batch == "same" else set()))
    r = dict(rec, meta=copy.deepcopy(rec["meta"]))
    if g.random() < 0.25:
        k = info[int(g.integers(len(info)))]
        r["meta"][k] = [r["meta"][k], "改坏"]
        return r, f"meta.{k}"
    ks = sorted(k for k in r if k != "meta" and k not in CONTACT and r[k].size and r[k].dtype.kind in "fiub")
    k = ks[int(g.integers(len(ks)))]
    v = r[k] = r[k].copy()
    raw = v.reshape(-1).view(np.uint8)
    i = int(g.integers(v.size)) * v.itemsize                        # 小端：第一个字节是最低位
    raw[i] ^= 1
    return r, k


def tally(new, batch):
    """这一对记录里，设计点名的几样各比了多少个数。"""
    n = {name: int(sum(v.size for k, v in new.items() if k != "meta" and pick(k))) for name, pick in GROUPS.items()}
    return {**n, "随机流": len(new["meta"].get("samples") or [])}


if __name__ == "__main__":
    r = {"action_cmd": np.zeros((3, 7)), "sampled": np.zeros(3, bool), "contact_mask": np.zeros((3, 1), np.uint32), "contact_bodies": np.array(["a"]), "contact_class": np.array(["b"]), "meta": {"seed": 1, "pid": 2, "steps": 3}}
    s = dict(r, meta={"seed": 1, "pid": 3, "steps": 3})
    assert compare(r, s, "flow") == (3, 3, 2, [])
    G = np.random.default_rng(0)
    assert all(compare(spoiled(r, G, "flow")[0], s, "flow")[3] for _ in range(200))
    print("逐位比较自检通过")
