"""新入口 · 乙：另写的一份重算（docs/gen2/new_entry.md "乙"那一节第 6 条）。只用 numpy 和标准库，不导入 cerebel：从原始记录重数、重比，和核对用的程序各写各的。

    python scripts/gen2_entry_b_recount.py runs/gen2_entry_b      # 打印一个 JSON：{名字: 数}；gen2_entry_b.py verify 会叫它，并逐项比
重放和插话：逐列比字节，除了 stage 有一处不同就算"不同的回合"。打字：每句话有没有回话，停和取消隔了几步，停住了几步。和上一遍比：逐列比字节，记的事去掉提交号、用时、进程号再比。按 Ctrl+C 的三次：几句、几步。
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

FULL = ["开饭 备餐 放到柜顶 停 换成盘子 停 继续 停 继续 取消 打开上层抽屉 重来", "备餐 盘子 停 继续 停 继续 打开炉子 只放到炉子 取消 打开上层抽屉 停 继续 重来", "拿起碗 放到盘子 退出"]
CUTS = ["打开炉子", "打开上层抽屉", "拿起碗", "把盘子推到炉子前"]


def read(p):
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    return json.loads(str(d.pop("meta"))), d


def touched(d):
    """接触按刚体名：两份记录的刚体表次序可能不同。"""
    return {str(b): d["contact_mask"][:, i].tobytes() for i, b in enumerate(d["contact_bodies"]) if d["contact_mask"][:, i].any()}


def same(a, b, skip=()):
    return a.keys() >= b.keys() and all(a[k].tobytes() == b[k].tobytes() and a[k].shape == b[k].shape for k in b if k not in skip and not k.startswith("contact")) and touched(a) == touched(b)


def replay(job):
    base, root, t = job
    m, a = read(Path(base) / "replay" / t["file"])
    o, b = read(Path(root) / t["old"])
    noise = [(s["step"], s["hist"], s["noise"]) for s in m["samples"]] == [(s["step"], s["hist"], s["noise"]) for s in o["samples"]]
    ok = len(a["stage"]) == len(b["stage"]) and same(a, b, ("stage",)) and noise
    off = np.flatnonzero(a["stage"] != b["stage"]) if len(a["stage"]) == len(b["stage"]) else np.zeros(0, int)
    lift = np.flatnonzero(a["lift"] > 0)
    if len(off):                                                    # 只许在抬手（连同里面停的那些步）
        ok = ok and off.tolist() == list(range(int(lift[0]) if a["pause"][off[0]] == 0 else int(off[0]), int(lift[-1]) + 1)) and (a["stage"][off] == b["stage"][off] - 1).all()      # 换过的那批是 3 变 2，别的 2 变 1
    return t["batch"], len(a["stage"]), not ok, len(off), sum(x["text"].startswith("放到哪儿？") for x in m["told"])


def cut(job):
    base, t = job
    (m, a), (o, b) = read(Path(base) / "cut" / t["file"]), read(Path(base) / "replay" / t["base"])
    more = [e for e in m["events"] if e["kind"] == "refused"]
    ok = same(a, b) and same(b, a) and len(more) == 1 and not [e for e in o["events"] if e["kind"] == "refused"] and len(m["events"]) == len(o["events"]) + 1 and [s["noise"] for s in m["samples"]] == [s["noise"] for s in o["samples"]]
    extra = [h["text"] for h in m["heard"]]
    for h in o["heard"]:
        extra.remove(h["text"])
    return len(a["stage"]), not ok, extra[0]


def before(job):
    base, old, name, f = job
    (m, a), (o, b) = read(Path(base) / name / f), read(Path(old) / name / f)
    for x in (m, o):
        for k in ("git_commit", "seconds", "pid"):
            x.pop(k, None)
    return m != o or a.keys() != b.keys() or any(a[k].tobytes() != b[k].tobytes() for k in a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--root", default=".")
    ap.add_argument("--before", default="runs/gen2_entry_b_fix3")
    a = ap.parse_args()
    plan = {n: json.loads((Path(a.base) / n / "plan.json").read_text())["tasks"] for n in ("replay", "cut")}
    with Pool(12) as pool:
        R, C = pool.map(replay, [(a.base, a.root, t) for t in plan["replay"]], 2), pool.map(cut, [(a.base, t) for t in plan["cut"]], 2)
        B = pool.map(before, [(a.base, Path(a.root) / a.before, n, t["file"]) for n in plan for t in plan[n]], 4)
    out = {}
    for g in ("run", "stop", "drop", "swap", "card"):
        x = [r for r in R if r[0] == g]
        out |= {f"重放 {g}": len(x), f"重放 {g} 步": sum(r[1] for r in x)}
    out |= {"重放 不同的回合": sum(r[2] for r in R), "stage 不同的步": sum(r[3] for r in R), "问的次数": sum(r[4] for r in R), "插话": len(C), "插话 步": sum(r[0] for r in C), "插话 不同的回合": sum(r[1] for r in C)} | {f"插“{w}”": sum(r[2] == w for r in C) for w in CUTS}
    S = [json.loads(x) for x in open(Path(a.base) / "typed/session.jsonl")]
    stops, still, late, words, lone = 0, 0, 0, 0, 0
    answered = {t["word"] for s in S for t in s["told"]}
    for s in S:
        with np.load(Path(a.base) / f"typed/round{s['round']}.npz") as z:
            mode = z["mode"].astype(str)
        held = mode != "run"
        still += int(held.sum())
        for h in s["heard"]:
            words += 1
            lone += h["i"] not in answered
            if h["text"] in ("停", "取消"):
                stops += 1
                want = "paused" if h["text"] == "停" else "still"
                late = max(late, int(np.flatnonzero(mode[h["step"]:] == want)[0]))      # 说的时候走完了 step 步：下一行就停住 = 隔 0 步
    whole = [FULL.index(x) for x in (" ".join(h["text"] for h in s["heard"]) for s in S) if x in FULL]
    if whole != [0, 1, 2]:
        raise SystemExit(f"三轮没有按次序各从头走完一次：{whole}")
    out |= {"打字 次": len(S), "打字 走完的": len(whole), "打字 没走完的": len(S) - len(whole), "打字 句": words, "打字 步": sum(s["steps"] for s in S), "停和取消": stops, "最多隔几步": late, "停住的步": still, "没有回话的": lone}
    hits = [r["dir"] for r in json.loads((Path(a.base) / "strike/report.json").read_text())["rows"] if r["met"]]
    logs = [[json.loads(x) for x in open(Path(a.base) / "strike" / d / "session.jsonl")] for d in hits]
    out |= {"和上一遍不同的记录": sum(B), "按 Ctrl+C 次": len(hits), "按 Ctrl+C 句": sum(len(s["heard"]) for x in logs for s in x), "按 Ctrl+C 步": sum(s["steps"] for x in logs for s in x)}
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
