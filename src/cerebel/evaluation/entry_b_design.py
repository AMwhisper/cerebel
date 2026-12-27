"""新入口 · 乙的核对清单（docs/gen2/new_entry.md 第 11 节和"乙"那一节）。只用标准库。不是新实验：重放旧记录，种子都是用过的，不报成功率。

  run   「停、继续、换、取消」乙"不停"的整串，每个去向实际抬过手的最小 10 个       → runs/gen2_stopgo_b/flow/
  stop  "停后继续"的整串，点名的 30 个，九段都有                                → runs/gen2_stopgo_b/flow_c/
  drop  取消 30 个                                                          → runs/gen2_stopgo_b/drop/
  swap  补二的"换"30 个，明说和照卡片                                          → runs/gen2_stopgo_fix3/swap/
  card  照卡片的旧流程，每个去向实际抬过手的最小 5 个                             → runs/gen2_stopgo_fix3/flow/run/on_card/
  cut   run 那 30 个，手里拿着碗的时候插一句不该接的，和新跑的 run 比
时刻表（times）从旧记录推：换成打的字，步数照旧。
"""
OUT = "runs/gen2_entry_b_fix4"                                      # 第一遍在 runs/gen2_entry_b：打字没有走完；第二遍在 runs/gen2_entry_b_fix：审出取消按在一步算到一半时的漏洞；第三遍在 runs/gen2_entry_b_fix2：审出停、取消连着说时停会被吞；第四遍在 runs/gen2_entry_b_fix3：审出第一次 Ctrl+C 会卡死、报错或者不走。每次补了都换目录全部重跑
BEFORE = "runs/gen2_entry_b_fix3"                                   # 重放、插话还要和上一遍逐列相同
GROUPS = ("run", "stop", "drop", "swap", "card")
BATCHES = ("replay", "cut")                                         # 跑两批：重放（上面五样一起）、插话
OLD_B, OLD_FIX = "runs/gen2_stopgo_b", "runs/gen2_stopgo_fix3"
RUN = {1: (0, 1, 2, 4, 5, 6, 7, 8, 9, 10), 5: (0, 2, 4, 5, 6, 7, 8, 9, 10, 11), 9: (0, 2, 4, 5, 6, 7, 8, 9, 10, 11)}
STOP = {1: (0, 17, 19, 22, 23, 41, 48, 55, 68, 85), 5: (0, 1, 2, 6, 9, 36, 47, 48, 70, 97), 9: (0, 1, 5, 6, 14, 15, 20, 55, 67, 81)}
CARD = {1: (0, 1, 2, 3, 4), 5: (0, 1, 2, 3, 4), 9: (0, 2, 3, 4, 5)}
DROP = {1: (0, 2, 5, 6, 7, 8, 9, 10, 11, 12), 5: (0, 1, 2, 4, 6, 7, 8, 9, 10, 11), 9: (0, 1, 2, 4, 5, 6, 7, 8, 9, 10)}
SWAP_N = 5
CUTS = ("打开炉子", "打开上层抽屉", "拿起碗", "把盘子推到炉子前")       # 插的话，按 ⌊第几个 ÷ 2⌋ % 4 轮流
CUT_WAIT, CUT_PLACE = 15, 10                                        # 双数的在停住后第几步插；单数的在说放哪儿以后第几步插
SHORT = {"拿起碗": "拿起碗", "rule-2": "备餐", "put the bowl on the stove": "放到炉子", "put the bowl on top of the cabinet": "放到柜顶", "put the bowl on the plate": "放到盘子", "turn on the stove": "打开炉子", "炉子": "炉子", "柜顶": "柜顶", "盘子": "盘子"}      # 旧记录里下达的 → 打的字


def tasks(name):
    """每项：哪一批、去向、编号、和哪个旧记录比、写到哪。cut 另有第几个（nth），和新跑的哪个比（base）。"""
    if name == "replay":
        return [t for g in GROUPS for t in tasks(g)]
    if name == "cut":
        return [dict(t, batch="cut", nth=i, base=t["file"], file=t["file"].replace("run/", "")) for i, t in enumerate(tasks("run"))]
    old = {"run": (RUN, OLD_B + "/flow/steps/A_{}_ep{:03d}.npz"), "stop": (STOP, OLD_B + "/flow_c/steps/C_{}_ep{:03d}.npz"), "drop": (DROP, OLD_B + "/drop/steps/X_{}_ep{:03d}.npz"), "card": (CARD, OLD_FIX + "/flow/run/on_card/retreat_{}_ep{:03d}.npz")}
    if name == "swap":
        return [{"batch": name, "way": way, "target": k, "episode": e, "old": f"{OLD_FIX}/swap/{way}/retreat_{k}_ep{e:03d}.npz", "file": f"swap/{way}_{k}_ep{e:03d}.npz"} for way in ("on", "on_card") for k in RUN for e in range(SWAP_N)]
    pick, path = old[name]
    return [{"batch": name, "way": "on_card" if name == "card" else "on", "target": k, "episode": e, "old": path.format(k, e), "file": f"{name}/{k}_ep{e:03d}.npz"} for k in pick for e in pick[k]]


def times(m, cut=None):
    """旧记录的信息 → 时刻表 {"first": 第一句, "when": {第几步的 on_tick: 话}, "late": {第几步结清以后: 话}, "end": 在第几步说退出}。
    cut：(第几个, 停住的那步)，手里拿着碗时插一句。"""
    say = [(c["step"], SHORT[c["instruction"]]) for c in m["commands"] if c["kind"] == "instruct"]
    first, when, late = say[0][1], dict(say[1:]), {}
    for e in m.get("layer", ()):
        if e["kind"] == "paused":
            late[e["step"]] = "停"
        elif e["kind"] == "cancelled" and e["step"] not in late and "取消" not in late.values():
            late[e["step"]] = "取消"
        elif e["kind"] == "unpaused":
            to = e["info"]["switched"]
            when[e["step"]] = "继续" if to is None else f"换成{SHORT[to]}"
    if cut is not None:
        nth, f = cut
        step = f + CUT_WAIT if nth % 2 == 0 else min(when) + CUT_PLACE
        when[step] = CUTS[nth // 2 % 4]
    if len(when) != len(say) - 1 + sum(e["kind"] == "unpaused" for e in m.get("layer", ())) + (cut is not None):
        raise ValueError(f"同一步要说两句：{when}")
    return {"first": first, "when": when, "late": late, "end": m["steps"]}


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in (*GROUPS, *BATCHES)}
    assert n == {"run": 30, "stop": 30, "drop": 30, "swap": 30, "card": 15, "replay": 135, "cut": 30} and [CUTS[i // 2 % 4] for i in range(9)] == ["打开炉子"] * 2 + ["打开上层抽屉"] * 2 + ["拿起碗"] * 2 + ["把盘子推到炉子前"] * 2 + ["打开炉子"]
    print(n)
