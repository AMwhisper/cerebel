"""新入口 · 甲：另写的一份重算（docs/gen2/new_entry.md 第 6 节第 5 条）。只用 numpy 和标准库，不导入 cerebel：从原始的逐步记录重算报表里的每一个数，和报表用的程序各写各的。

    python scripts/gen2_entry_recount.py runs/gen2_entry      # 打印一个 JSON：{名字: 数}；gen2_entry.py verify main 会叫它，并逐项比
停满那一步从爪子和"停住"那列另找；移位从第一步到最后一步；手碰碗 = 左指、右指、手掌在 25 个子步里任何一次；卡住 = 移位里有一相走满了 60 步，或者整回合到了上限。
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np

SAY = ["开中层抽屉", "碗放炉子", "酒瓶放柜顶", "开上层抽屉", "碗放上层抽屉", "碗放柜顶", "推盘子", "奶酪放碗里", "碗放盘子", "酒瓶放酒架", "拿起碗"]
KEYS = ("n", "reached", "fit", "moved", "touch", "lost", "touch_lift", "drag", "fell", "stuck", "still", "touch_tail", "lost_tail", "drag_max")


def one(job):
    path, arm, k, i = job
    with np.load(path) as z:
        m, hold, phase, stage, pred, mask, cls = json.loads(str(z["meta"])), z["hold"].astype(int), z["phase"].astype(int), z["stage"].astype(int), z[f"pred{k}"].astype(bool), z["contact_mask"], z["contact_class"].astype(str)
        height = z["state_eef_pos"][:, 2]
        bowl = z["state_obj_pos"][:, m["state_objects"].index("akita_black_bowl_1")]
    out = dict.fromkeys(KEYS, 0) | {"arm": arm, "k": k, "say": SAY[i % 11], "i": i, "n": 1, "shaky": m["finish"] == "refused:hand_full", "drag_max": None, "lifted": 0, "not_clear": 0}
    open_ = np.flatnonzero((hold == -1) & (stage == 1))             # 放好以后张着爪停住的那些步；第 60 步停满
    if len(open_) < 60:
        return out
    s, hand = int(open_[0]) + 60, (mask[:, np.isin(cls, ["finger_l", "finger_r", "palm"])] != 0).any(1)
    mv = np.flatnonzero(phase >= 0)
    lifted = arm == "new"                                           # 新的那支，停满以后一定抬 20 步；现在的那支接这 11 句都不抬
    end = int(mv[-1]) + 1 if len(mv) else s + 20 * lifted
    if lifted:
        out.update(lifted=1, not_clear=int(height[s + 20] - height[s] < 0.05))
    fit = bool(pred[s - 1])
    out.update(reached=1, fit=int(fit))
    if not fit:
        return out
    out.update(lost=int(not pred[end - 1]), touch_lift=int(lifted and hand[s:s + 20].any()), touch_tail=int(hand[end:].any()), lost_tail=int(pred[end - 1] and not pred[-1]), still=int(not len(mv)))
    if len(mv):
        go = bowl[mv[0]: end + 1]
        far = float(np.linalg.norm(go - go[0], axis=1).max())
        full = any((phase == j).sum() >= 60 for j in range(4))
        out.update(moved=1, touch=int(hand[mv].any()), drag=int(far > 0.01), fell=int(go[-1][2] < go[0][2] - 0.03), drag_max=far, stuck=int(full or m["finish"] == "max_total_steps"))
    return out


def add(rows):
    out = {k: sum(r[k] for r in rows) for k in KEYS if k != "drag_max"}
    return out | {"drag_max": max((r["drag_max"] for r in rows if r["drag_max"] is not None), default=None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    for k, v in (("n_top", 220), ("n_side", 44), ("need_pairs", 176), ("need_each", 10)):
        ap.add_argument(f"--{k}", type=int, default=v)
    a = ap.parse_args()
    jobs = [(f"{a.root}/top/steps/{w}_5_ep{i:03d}.npz", w, 5, i) for w in ("old", "new") for i in range(a.n_top)] + [(f"{a.root}/side/steps/new_{k}_ep{i:03d}.npz", "new", k, i) for k in (1, 9) for i in range(a.n_side)]
    with Pool(12) as pool:
        R = pool.map(one, jobs, 4)
    pick = lambda **kw: [r for r in R if all(r[k] == v for k, v in kw.items())]
    top = {w: add(pick(arm=w, k=5)) for w in ("old", "new")}
    side = {k: add(pick(k=k)) for k in (1, 9)}
    both = [x["say"] for x, y in zip(pick(arm="old", k=5), pick(arm="new", k=5)) if x["fit"] and y["fit"] and x["moved"] and y["moved"]]
    each = {s: both.count(s) for s in SAY}
    out = {"对": len(both), "够": len(both) >= a.need_pairs and min(each.values()) >= a.need_each, "不稳": sum(r["shaky"] for r in R)}
    for name, v in [("柜顶 old", top["old"]), ("柜顶 new", top["new"]), ("去向 1", side[1]), ("去向 9", side[9]), *((f"{s} {w}", add(pick(arm=w, k=5, say=s))) for s in SAY for w in ("old", "new"))]:
        out.update({f"{name} {k}": v[k] for k in KEYS})
    out.update({f"{s} 对": n for s, n in each.items()})
    clear = {k: (sum(r["lifted"] for r in pick(arm="new", k=k)), sum(r["not_clear"] for r in pick(arm="new", k=k))) for k in (5, 1, 9)}
    for k, (x, y) in clear.items():
        out.update({f"退开 {k} lifted": x, f"退开 {k} not_clear": y})
    old, new = top["old"], top["new"]
    one_, two = new["touch"] <= 1, new["lost"] <= 2 and new["lost"] <= old["lost"]
    out.update({"判据 touch": one_, "判据 lost": two, "判据 passed": one_ and two})
    share, stuck = lambda lo, hi: old["fit"] > 0 and lo / 100 <= old["touch"] / old["fit"] <= hi / 100, sum(y for _, y in clear.values())
    quiet = side[1]["touch"] + side[9]["touch"] == 0 and side[1]["lost"] + side[9]["lost"] == 0
    verdict = {"Claude 1": new["touch"] == 0 and one_ and two, "Claude 2": share(30, 50), "Claude 3": 3 <= old["lost"] <= 13 and new["lost"] in (0, 1), "Claude 4": stuck == 0, "Claude 5": quiet,
               "Astra 1": 182 <= new["fit"] <= 208, "Astra 2": share(30, 48), "Astra 3": new["touch"] <= 1 and new["touch_lift"] >= 5, "Astra 4": 3 <= old["lost"] <= 12 and new["lost"] <= 2 and new["lost"] < old["lost"], "Astra 5": stuck <= 1 and quiet}
    out.update({f"预测 {k}": "成立" if v else "不成立" for k, v in verdict.items()})
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
