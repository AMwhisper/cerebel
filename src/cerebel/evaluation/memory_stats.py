"""教一次，留得住：核对、评分和报表（设计见 docs/gen2/skill_memory.md 第 4、5 节）。只用 numpy，离线读逐步记录。

做对 = 三条都满足：两件都报完成；做成的先后和说的一致；结束时两件都成立。
  先后不听执行器和上层的：从逐步记录另算两个谓词各自第一次连续 10 步成立的那一步，谁在前。同一步到、或者缺一个，记"先后未证实"，不算做对。
主数 = 同一个编号，两种顺序都做对的比例；区间按 50 个起点整簇有放回重抽 10,000 次，default_rng(20261228)，2.5% 和 97.5% 分位。
"程序有没有按卡片走"和"动作有没有做对"是两件事，两张表分开。
"""
import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation.confirm_rules import first_run
from cerebel.evaluation.memory_design import BOWL, CI_SEED, DRAWS, GATE, HOLD, NAMES, ORDER, SAY, STOVE

EXTRA = ("actor", "phase", "instr", "pred_bowl", "pred_stove")
WHY = {"done": "两件都报完成", "not_true": "做完了但某件不成立", "lost": "某件丢了", "timeout": "超时"}


def reported(rec):
    """从逐步的谓词、移位标记和下达的步，重新算每条原子指令报完成的步（不看运行时给的数）→ [[步, 指令], ...]。"""
    atoms, T, out = rec["meta"]["atoms"], len(rec["pred"]), []
    for k, (s, text, _) in enumerate(atoms):
        stop = atoms[k + 1][0] if k + 1 < len(atoms) else T
        p, c = rec["pred_bowl"] if text == BOWL else rec["pred_stove"], 0
        for t in range(s + 1, stop + 1):
            c = c + 1 if rec["actor"][t - 1] == 0 and p[t - 1] else 0
            if c == HOLD:
                out.append([t, text])
                break
    return out


def self_check(rec):
    """一个记录自己前后对不对得上 → 问题列表。"""
    m, bad = rec["meta"], []
    T = m["steps"]
    ok = lambda cond, what: None if cond else bad.append(what)
    for k in (*hs.STEP_KEYS, *EXTRA, "contact_mask"):
        ok(k in rec and len(rec[k]) == T, f"{k} 的长度")
    for k in hs.STATE_KEYS:
        ok(k in rec and len(rec[k]) == T + 1, f"{k} 的长度")
    if bad:
        return bad
    nan, move = np.isnan(rec["action_policy"]), rec["actor"] == 1
    ok(np.array_equal(nan.all(1), move) and np.array_equal(nan.any(1), move), "action_policy 的缺失不等于移位步")
    ok(np.array_equal(rec["phase"] >= 0, move) and not m["missing"], "移位的相，或标为缺失的")
    for k in (*hs.STEP_KEYS[1:], *hs.STATE_KEYS):
        ok(rec[k].dtype.kind != "f" or np.isfinite(rec[k]).all(), f"{k} 有 NaN")
    ok(np.array_equal(rec["pred"], rec["pred_bowl"]), "pred 应当就是放碗的谓词")
    ok(m["end_pred"] == [bool(rec["pred_bowl"][-1]), bool(rec["pred_stove"][-1])], "结束时的谓词")
    want = np.zeros(T, int)
    for s, text, _ in m["atoms"]:
        want[s:] = (BOWL, STOVE).index(text)
    ok(np.array_equal(rec["instr"], want), "每一步在做哪条指令，与下达的对不上")
    mine = reported(rec)
    if (m.get("report") or {"info": {}})["info"].get("why") == "lost":
        mine = [x for x in mine if x[0] < T]                        # 同一步丢了又报完成的，按规矩算丢了，不算报完成
    ok(mine == m["done"], f"报完成的步 {m['done']}，从逐步记录算是 {mine}")
    ok(int(move.sum()) == sum(c["steps"] for c in m["start_checks"] if c["repositioned"]) or m["finish"].startswith("handback:lost"), "移位步数")
    return bad


def row_of(rec):
    """一个回合一行：三条标准分开列。order 是应当的先后。"""
    m = rec["meta"]
    order = ORDER[m["against"]]
    first = {t: first_run(rec["pred_bowl" if t == BOWL else "pred_stove"], HOLD) for t in order}
    a, b = first[order[0]], first[order[1]]
    unsure = a is None or b is None or a == b
    r = {"group": m["group"], "system": m["system"], "against": m["against"], "episode": m["episode"], "start": m["start"], "seed": m["seed"], "steps": m["steps"], "finish": m["finish"],
         "both": {t for _, t in m["done"]} == set(order), "order": not unsure and a < b, "unsure": unsure, "end": all(m["end_pred"]), "end_pred": m["end_pred"],
         "first": [a, b], "done": m["done"]}
    return dict(r, right=r["both"] and r["order"] and r["end"])


def rate(x, start):
    """0/1 的比例和按起点整簇重抽的 95% 区间。"""
    x, start = np.asarray(x, int), np.asarray(start)
    u = np.unique(start)
    k, n = np.array([x[start == s].sum() for s in u]), np.array([np.sum(start == s) for s in u])
    pick = np.random.default_rng(CI_SEED).integers(0, len(u), (DRAWS, len(u)))
    return {"k": int(x.sum()), "n": len(x), "rate": float(x.mean()), "ci": [float(q) for q in np.quantile(k[pick].sum(1) / n[pick].sum(1), [0.025, 0.975])]}


def both_orders(rows):
    """{甲: 行, 乙: 行} 按编号配对 → 主数和各自做对多少。"""
    by = {o: {r["episode"]: r for r in rows if r["against"] == o} for o in ORDER}
    eps = sorted(by["A"])
    if eps != sorted(by["B"]):
        raise ValueError("甲、乙的编号对不上")
    start = [by["A"][e]["start"] for e in eps]
    out = {o: rate([by[o][e]["right"] for e in eps], start) for o in ORDER}
    return dict(out, both=rate([by["A"][e]["right"] and by["B"][e]["right"] for e in eps], start))


def rate_text(p):
    return f"{p['k']}/{p['n']} = {p['rate']:.1%}（{p['ci'][0]:.1%}～{p['ci'][1]:.1%}）"


def score_table(rows):
    """动作有没有做对：甲、乙各一行。"""
    body = []
    for o in ORDER:
        x = [r for r in rows if r["against"] == o]
        n = lambda k: sum(bool(r[k]) for r in x)
        body.append([f"{NAMES[o]}：先{SAY[ORDER[o][0]]}，再{SAY[ORDER[o][1]]}", len(x), n("both"), n("order"), n("unsure"), n("end"), f"**{n('right')}**"])
    return hs.table(["", "回合", "两件都报完成", "先后和说的一致", "先后未证实", "结束时都成立", "做对"], body)


def main_lines(rows):
    p = both_orders(rows)
    return [f"- **同一个编号两种顺序都做对：{rate_text(p['both'])}**", f"- 甲 {rate_text(p['A'])}；乙 {rate_text(p['B'])}"]


def wrong_table(rows, expect):
    """没做对的逐个列。expect：{(顺序, 编号): 推算}。"""
    body = []
    for r in rows:
        if not r["right"]:
            e = expect[r["against"], r["episode"]]
            body.append([NAMES[r["against"]], r["episode"], r["start"], "、".join(f"第 {s} 步{SAY[t]}" for s, t in r["done"]) or "—", f"{r['finish']}，{r['steps']} 步",
                         f"{SAY[BOWL]} {'✓' if r['end_pred'][0] else '✗'}　{SAY[STOVE]} {'✓' if r['end_pred'][1] else '✗'}", f"第 {e['stop']} 步，{WHY[e['why']]}" + (f"（{'、'.join(SAY[t] for t in e['which'])}）" if e["which"] else "")])
    return hs.table(["", "编号", "起点", "报完成", "脚本怎么结束", "结束时", "照规矩应当停在"], body)


def compare(rec, script, e):
    """照记忆做的一个回合，与脚本逐位比到推算的停点，再核停点、理由、跳过和下达 → (比过的步数, 不同的项)。"""
    m, k = rec["meta"], e["stop"]
    bad = hs.prefix_diff(rec, script, k, EXTRA)
    atoms = [x[:2] for x in m["atoms"]]
    bad += [] if atoms == e["issued"] == [x[:2] for x in script["meta"]["atoms"] if x[0] < k] else ["下给中间层的原子指令"]
    bad += [] if m["steps"] == k else [f"停在第 {m['steps']} 步，应为 {k}"]
    if e["said"]:
        rep = m["report"] or {"kind": None, "info": {}, "step": None}
        want = ("done", "complete") if e["why"] == "done" else ("handback", e["why"])
        got = (rep["kind"], rep["info"].get("why"))
        bad += [] if got == want else [f"报的是 {got}，应为 {want}"]
        bad += [] if rep["info"].get("which", []) == e["which"] and rep["step"] == k else [f"说的是哪件 {rep['info'].get('which')}，应为 {e['which']}"]
        bad += [] if rep["info"].get("skipped") == e["skipped"] else [f"跳过 {rep['info'].get('skipped')}，应为 {e['skipped']}"]
    else:
        bad += [] if m["report"] is None and m["finish"] == "timeout" else ["第一件没做好，不应当说口令"]
    done = {t: s for s, t in m["done"]}
    return k, bad + ([] if done == e["done"] else [f"报完成 {done}，应为 {e['done']}"])


def gate(rows):
    return {o: {"right": sum(r["right"] for r in rows if r["against"] == o), "passed": sum(r["right"] for r in rows if r["against"] == o) >= GATE} for o in ORDER}


def predictions(script_rows, mem_rows=None, wrong=None, stops=None):
    """双方的预测 → [(谁的第几条, 内容, 数, 判定)]。第三关的数没给时，相关的记"不可判"。
    "中途停下的"读作因为某件丢了而停（设计第 3 节第 1 条），超时另列；这个读法在跑之前写定。"""
    p = both_orders(script_rows)
    judge = lambda ok: "不可判" if ok is None else "成立" if ok else "不成立"
    out = [("Claude 1", "第二关甲 ≥ 184/200，乙 ≥ 176/200", f"甲 {p['A']['k']}，乙 {p['B']['k']}", judge(p["A"]["k"] >= 184 and p["B"]["k"] >= 176)),
           ("Claude 2", "同一编号两种顺序都做对 ≥ 164/200", f"{p['both']['k']}", judge(p["both"]["k"] >= 164))]
    if mem_rows is None:
        return out + [("Claude 3", "第三关程序 0 处不符；中途停下的合起来 ≤ 6 个，都是炉子丢了", "没跑", judge(None)), ("Astra 1", "受控比较的那一段与脚本逐位相同", "没跑", judge(None)),
                      ("Astra 2", "第二关两种顺序都做对 ≥ 151/200", f"{p['both']['k']}", judge(p["both"]["k"] >= 151))]
    lost = [s for s in stops if s["why"] == "lost"]
    return out + [("Claude 3", "第三关程序 0 处不符；中途停下的（因丢了而停，甲乙照记忆做的 400 个里）≤ 6 个，都是炉子丢了", f"不符 {wrong}；停下 {len(lost)} 个，其中炉子丢了 {sum(s['which'] == [STOVE] for s in lost)} 个",
                   judge(wrong == 0 and len(lost) <= 6 and all(s["which"] == [STOVE] for s in lost))),
                  ("Astra 1", "两种顺序在受控比较的那一段与对应脚本逐位相同，只允许独立推得的停止或跳过", f"不符 {wrong}", judge(wrong == 0)),
                  ("Astra 2", "第二关两种顺序都做对 ≥ 151/200", f"{p['both']['k']}", judge(p["both"]["k"] >= 151))]


if __name__ == "__main__":
    r = rate([i % 50 < 40 for i in range(200)], [i % 50 for i in range(200)])
    assert r["k"] == 160 and r["ci"][0] < 0.8 < r["ci"][1]
    print("评分自检通过：", rate_text(r))
