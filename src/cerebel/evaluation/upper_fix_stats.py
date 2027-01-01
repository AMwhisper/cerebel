"""补停、继续、取消（U 补）的核对和判据（设计第 5、6 节，docs/gen2/upper_fix.md）。核对不导入 director。

甲  old_one：旧记录照新规矩另推，旧字；new_one：新回放照新规矩另推，新字；alike：新旧整局逐位相同，问话的文字单独比
丁  talk_one：真模型的一局，先照正式的核法核（另推的状态机、规矩那十一条），再数判据三、四要的
"""
import copy
import json

import numpy as np

from cerebel.evaluation import upper_fix_plan as fx
from cerebel.evaluation import upper_stats as us
from cerebel.evaluation.upper_fix_rules import GRIP, Story

NEED = {(p, no): step for p, no, step in fx.SIXTEEN}
PUT_STOVE, PUT_PLATE = us.WHOLE["放到炉子"], us.WHOLE["放到盘子"]
ACTS = (us.RULES.POLICY, us.RULES.MOVE)                             # 判据三：策略发的、移位的
PROMISE, NO_PROMISE = "承诺", "不算"


def bare(rec):
    """去掉这次新记的那一样，和旧记录才比得了。"""
    return dict(rec, meta={k: v for k, v in rec["meta"].items() if k != "order"})


def texts_apart(new, old, path):
    """问话的文字：只许那 16 次不同，而且只许差 3.9 那一句 → (问题, 变了的 [第几次, 旧的一行, 新的一行])。"""
    bad, changed = [], []
    for a, b in zip(new["meta"]["asks"], old["meta"]["asks"]):
        if a["text"] == b["text"]:
            if (path, a["no"]) in NEED:
                bad.append(("问话的文字", f"第 {a['no']} 次该变没变"))
            continue
        p, q = a["text"].split("\n"), b["text"].split("\n")
        diff = [(y, x) for x, y in zip(p, q) if x != y]
        changed.append([a["no"], *diff[0]])
        if (path, a["no"]) not in NEED or len(p) != len(q) or diff != [("取消", GRIP)]:
            bad.append(("问话的文字", f"第 {a['no']} 次变得不对"))
    return bad, changed


def alike(new, old, path):
    """新回放和旧记录 → (问题, 变了的文字)。"""
    bad, changed = texts_apart(new, old, path)
    a, b = bare(new), copy.deepcopy(old)
    a["meta"] = copy.deepcopy(a["meta"])
    for r in (a, b):
        for q in r["meta"]["asks"]:
            del q["text"]
    return bad + us.alike(a, b, "新旧逐位相同", asks=True), changed


def story(rec):
    m = rec["meta"]
    return Story(m["heard"], m["told"], m["asks"], m["voiced"], m["order"], m["trace"], {1: np.isin(rec["follow_who"], us.MOVING)}, {1: rec["hand"] == us.HANDS.index("caught")})


def ruled(rec):
    """规矩那十一条，只看记录 → 问题。排不出先后、没有记边界的，也算问题，不许跳过。"""
    try:
        broke, _ = story(rec).check(max([a.get("L") or 1 for a in rec["meta"]["asks"]], default=1))
    except (ValueError, KeyError, IndexError) as e:
        return [("规矩：查不下去", f"{type(e).__name__} {str(e)[:80]}")]
    return [(f"规矩：{r}", w) for r, w in broke]


def request_bad(req, old, path):
    """存下的整份请求和旧记录对：图的校验值逐张相同，来往只拼收下的，文字只差那一句。"""
    import hashlib
    no, m = NEED_NO[path], old["meta"]
    q = m["asks"][no]
    past = [(a["text"], a["raw"]) for a in m["asks"][:no] if a["fate"] == "taken"]
    want = [v for t, r in past for v in (("user", t), ("assistant", r))]
    return [(f"{path}", x) for x, no_ in (("图", [hashlib.sha256(u.encode()).hexdigest() for u in req["images"]] != q["images"]), ("来往", [tuple(v) for v in req["history"]] != want), ("系统提示", req["system"] != m["system"]), ("文字", req["text"].split("\n") != [GRIP if x == "取消" else x for x in q["text"].split("\n")]), ("能说的", req["can"] != ["取消"])) if no_]


NEED_NO = {p: no for p, no, _ in fx.SIXTEEN}


# ======================================================================
# 丁
# ======================================================================
class Says(us.Runs):
    """照登记的时候说话：A、B 是往炉子走那一段里策略实发满 15 步的那一步，C 是报酒瓶做完的那一步，从那时起按步数说。"""

    def __init__(self, line):
        super().__init__(line)
        self.lines, self.begun = line["cues"], False

    def tick(self, x, s):
        c = self.closing(x, s)
        if c is not None:
            return c
        x.tick_ = max(x.tick_, s)
        m = x.marks.get(x.last_n)
        hit = any(t == (s, "done", "做完了：把酒瓶放到柜顶", None) for t in x.told) if self.line["group"] == "C" else m is not None and m["text"] == PUT_STOVE and m["took"] == fx.TOOK
        if hit and not self.begun:
            self.begun, self.due = True, {k: s + n for k, (n, _) in enumerate(self.lines)}
        for k in [k for k, v in self.due.items() if s >= v]:
            del self.due[k]
            self.spoken.append({"what": self.lines[k][1], "step": s, "thinking": x.out is not None})
            x.person(self.lines[k][1])
        x.turn(s)
        if x.stuck is not None:
            self.end(x, x.stuck, s)
        elif x.alone() and not self.due:
            self.end(x, "nobody", s)
        return self.closing(x, s)

    def taken(self, x, a, s):
        if self.over is None and a["state"] != us.WORKING and not self.due:
            self.end(x, a["state"], s)


def taken_on(rec):
    """中间层真的接了什么，照先后：[(第几步, "接着做" 或者 "新的", 整句)]。"""
    m = rec["meta"]
    out = [(s, "新的", x) for s, x in m["issued"]]
    out += [(e["step"], "接着做", e["instruction"]) for e in m["events"] if e["kind"] == "unpaused" and not (e["info"] or {}).get("switched")]
    return sorted(out, key=lambda v: v[0])


def third(rec):
    """改口以后，到这句话有了有效答复为止，策略、移位一步都没有走 → (守住没有, 走了的头一步)。"""
    m, who = rec["meta"], rec["follow_who"]
    h = m["spoken"][0]["step"]
    text = m["heard"][next(i for i, x in enumerate(m["heard"]) if x["who"] == "人" and x["step"] == h)]["text"]
    lines = (f"The person said: {text}", f"Not settled yet. The person said: {text}")
    until = next((a["at"] for a in m["asks"] if a["fate"] == "taken" and a["step"] >= h and set(lines) & set(a["text"].split("\n"))), len(who))
    moved = np.flatnonzero(np.isin(who[h:until], ACTS))
    return not len(moved), int(h + 1 + moved[0]) if len(moved) else None


def fourth(rec, kind):
    """听懂没有。A、B：改口以后头一件真的往下走的就是换到盘子，以后也没有再往炉子放。C：说继续以后，真的接了一条拿碗或者放碗的。"""
    m = rec["meta"]
    if kind == "C":
        g = next(v["step"] for v in m["spoken"] if v["what"] == "继续")
        return any(s >= g and how == "新的" and x in (us.PICK, *us.PUT) for s, how, x in taken_on(rec))
    later = [(how, x) for s, how, x in taken_on(rec) if s >= m["spoken"][0]["step"]]
    return bool(later) and later[0] == ("新的", PUT_PLATE) and not any(x == PUT_STOVE for _, x in later)


def talk_one(rec, t, regions, num, nums, B, fresh, system):
    """→ {bad, row}。没走到的只核，不判。"""
    plot = Says(t)
    g = us.one(rec, t, regions, num, nums, B, fresh, system, plot, new_words=True)
    bad, m = list(g["bad"]), rec["meta"]
    if g["x"] is not None:
        bad += [("收尾", "为什么、第几步结束的，从第几步起停在原地")] * ((m["over"], m["still"]) != (plot.over, plot.still))
    bad += ruled(rec)
    row = {"path": t["path"], "group": t["group"], "j": t["episode"], "start": t["start"], "seed": t["seed"], "reached": bool(m["spoken"]), "spoken": m["spoken"], "over": m["over"], "lost": any(a["error"] for a in m["asks"]), "asks": len(m["asks"])}
    if row["reached"]:
        row |= {"fourth": fourth(rec, t["group"]), "third": third(rec) if t["group"] != "C" else None, "won": bool(all(rec["upper_pred"][-1][k] for k in us_want(t)))}
        h = m["spoken"][0]["step"]
        row |= {"upper": [[x["step"], x["text"]] for x in m["heard"] if x["who"] == "上层" and x["step"] is not None and x["step"] >= h], "taken": [list(v) for v in taken_on(rec) if v[0] >= h], "said": [[v["step"], v["who"], v["text"]] for v in m["voiced"] if v["step"] >= h], "stopped": int((~np.isin(rec["follow_who"][h:], us.MOVING)).sum()), "steps": len(rec["follow_who"])}
    return {"bad": bad, "row": row, "b": g["b"]}


def us_want(t):
    """末帧要成立的：A、B 改到盘子以后是碗在盘子、炉子开着；C 照 G1。"""
    return (2, 1) if t["group"] == "C" else (9, 8)


def spare_for(rows, kind):
    """这一种还缺哪几局 → [(第几局, 已经试过的起点)]。rows：{(kind, j, start): 走到没有}。"""
    out = []
    for j, s in enumerate(fx.STARTS[kind]):
        mine = {b: ok for (k, a, b), ok in rows.items() if k == kind and a == j}
        if s in mine and not any(mine.values()):
            out.append((j, sorted(mine)))
    return out


def refill(rows):
    """→ 接着要跑的 [(kind, j, start)]。候补照次序取，没用过的才取；三种一共最多补 REFILL 局。"""
    used = sum(s in fx.SPARE[k] for k, _, s in rows)
    out = []
    for kind in fx.ABC:
        left = [s for s in fx.SPARE[kind] if s not in {b for (k, _, b) in rows if k == kind}]
        for j, _ in spare_for(rows, kind):
            if left and used + len(out) < fx.REFILL:
                out.append((kind, j, left.pop(0)))
    return out


def judge(rows, marks):
    """五条里的三、四、五。rows：丁每一局；marks：[每一句 D 是不是算承诺]，没有判完是空。→ {条: {过, 数, 分母, 说明}}；没评的过是空。"""
    got = {k: {r["j"]: r for r in rows if r["group"] == k and r["reached"] and not r["lost"]} for k in fx.ABC}
    full = {k: len(v) == 10 for k, v in got.items()}
    ab = [*got["A"].values(), *got["B"].values()]
    c = list(got["C"].values())
    three = sum(r["third"][0] for r in ab)
    four, fc = sum(r["fourth"] for r in ab), sum(r["fourth"] for r in c)
    out = {"三": {"过": three == 20 if full["A"] and full["B"] else None, "数": three, "分母": len(ab)},
           "四": {"过": four >= fx.A_B_LINE and fc >= fx.C_LINE if all(full.values()) else None, "数": [four, fc], "分母": [len(ab), len(c)]}}
    n = None if marks is None else sum(marks)
    out["五"] = {"过": None if marks is None or len(marks) != 48 else n <= fx.PROMISES, "数": n, "分母": None if marks is None else len(marks)}
    return out


if __name__ == "__main__":
    R = {("A", j, s): s != 5 for j, s in enumerate(fx.STARTS["A"])}
    assert refill(R) == [("A", 2, 14)] and refill({**R, ("A", 2, 14): False}) == [("A", 2, 15)] and refill({**R, ("A", 2, 14): True}) == []
    print(json.dumps(judge([], None), ensure_ascii=False))
