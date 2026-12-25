"""放稳确认：两个查谓词的对照、评分、配对统计（二代 V2.1，定义见 docs/gen2/confirm_freeze.md 第 2～5 节，只用 numpy）。

这里用的都是评估端的量（谓词、接触、未来几步），规则看不到它们：规则在 confirm_rules.py，只收 Observables。

特权对照（读仿真谓词；#1 的谓词要查接触）：
  谓词连续 n 步     第一个使谓词在第 r−n+1 … r 步后都成立的 r，n = 10（现行）、20
评分（r = 首报步，τ = 谓词首次成立的步）：
  按时      r ≤ τ+50。没报 = 漏报，r > τ+50 = 晚报；两者的 0/1 都记 0，晚报另列个数。"报出数"只数按时的
  稳定区间  存在 t ≤ r，放稳(t) 成立（place_labels.settled），并且 t … r 每一步谓词为真、没有手碰碗、有目标支撑、‖d_k − d_t‖ < 1 毫米。
            事后真值，要看未来
  放稳(r)   放稳(t) 取 t = r
  手碰着    第 r 步里手指或手掌至少一个子步碰着碗
配对差（paired）：同一回合 0/1 之差的平均。区间：每条指令内对起点整簇有放回重抽，同一次重抽所有模型共用；
  10,000 次，default_rng(20261225)，取 2.5% 和 97.5% 分位。另给胜负数和 McNemar 精确检验。
"""
import numpy as np

from cerebel.evaluation import place_labels as pl
from cerebel.evaluation.confirm_rules import Observables, first_run, geometry_wait, inside, rule_a, rule_b
from cerebel.evaluation.follow import mcnemar_exact

LATEST = 50                                                         # 按时 = 不晚于 τ+50
SEED, BOOT = 20261225, 10_000
B, P10, P20, GEOM, A = "规则乙", "谓词连续 10 步", "谓词连续 20 步", "几何首次 + 20 步", "规则甲"
METHODS = (B, P10, P20, GEOM, A)


def observe(rec):
    """逐步记录 → Observables：只取 State 的位置、开度和下发的夹爪命令。"""
    m = pl.meta_of(rec)
    q = np.asarray(rec["state_gripper_qpos"], float)
    return Observables(m["site"], np.asarray(rec["state_obj_pos"], float)[:, m["state_objects"].index(m["object"])],
                       np.asarray(rec["state_site_pos"], float)[:, m["state_sites"].index(m["site"])],
                       q[:, 0] - q[:, 1], np.asarray(rec["action_cmd"], float)[:, -1])


def predicate_run(rec, n):
    """特权对照：仿真谓词连续成立 n 步。"""
    return first_run(np.asarray(rec["pred"], bool), n)


def first_reports(rec):
    """五个办法的首报步（没有为 None）。"""
    obs = observe(rec)
    return {B: rule_b(obs), P10: predicate_run(rec, 10), P20: predicate_run(rec, 20), GEOM: geometry_wait(obs), A: rule_a(obs)}


def in_stable(ok, d, settled, r):
    """r 是否落在稳定区间。ok [T]（谓词、无手、支撑都满足）和 settled [T] 的下标 0 = 第 1 步；d [T+1] 的下标就是步号。"""
    for t in range(r, 0, -1):
        if not ok[t - 1]:
            return False
        if settled[t - 1] == 1 and np.linalg.norm(d[t:r + 1] - d[t], axis=1).max() < pl.STILL:
            return True
    return False


def score(rec, reports=None):
    """一个回合 → {办法: {r, …}}。成功回合另有 rel = r − τ、on_time、late、stable、settled、hand（后三项没按时报都是 False）；失败回合只有 r。"""
    m = pl.meta_of(rec)
    reports, tau = reports or first_reports(rec), m["tau"]
    if tau is None:
        return {name: {"r": r} for name, r in reports.items()}
    c, d, s = pl.contact_series(rec, m["site"]), pl.rel_pos(rec, m), pl.settled(rec)
    ok = np.asarray(rec["pred"], bool) & ~c["hand"] & c["support"]
    out = {}
    for name, r in reports.items():
        on = r is not None and r <= tau + LATEST
        out[name] = {"r": r, "rel": None if r is None else r - tau, "on_time": on, "late": r is not None and not on,
                     "stable": on and in_stable(ok, d, s, r), "settled": on and bool(s[r - 1] == 1), "hand": on and bool(c["hand"][r - 1])}
    return out


def report_detail(rec, r):
    """误报逐条审要看的量：第 r 步的几何、开度、命令、接触、碗最近 10 步走了多少。"""
    m, obs = pl.meta_of(rec), observe(rec)
    c, I = pl.contact_series(rec, m["site"]), inside(obs)
    return {"r": r, "T": len(obs.grip), "d": [round(float(x), 5) for x in obs.d[r]], "inside_last5": [bool(x) for x in I[max(0, r - 4):r + 1]],
            "inside_steps": int(I[1:].sum()), "width": round(float(obs.width[r]), 5), "grip_open": bool(obs.grip[r - 1] < 0), "pred": bool(rec["pred"][r - 1]),
            "pred_steps": int(np.sum(rec["pred"])), "hand": bool(c["hand"][r - 1]), "support": bool(c["support"][r - 1]),
            "moved_10": round(float(np.linalg.norm(obs.d[max(0, r - 10):r + 1] - obs.d[r], axis=1).max()), 5)}


# ======================================================================
# 汇总。rows：每个成功回合一行，{"k": 指令, "start": 起点, "scores": score() 的结果}
# ======================================================================
def summary(rows, name):
    """一个办法在一批成功回合上的计数和首报时刻的分布（只算按时的）。"""
    s = [r["scores"][name] for r in rows]
    rel = sorted(x["rel"] for x in s if x["on_time"])
    q = lambda p: float(np.percentile(rel, p)) if rel else None
    return {"n": len(s), "on_time": len(rel), "late": sum(x["late"] for x in s), "missed": sum(x["r"] is None for x in s), "stable": sum(x["stable"] for x in s),
            "settled": sum(x["settled"] for x in s), "hand": sum(x["hand"] for x in s), "before_tau": sum(v < 0 for v in rel), "median": q(50),
            "quantiles": {p: q(p) for p in (0, 10, 25, 50, 75, 90, 100)}, "rel": rel}


def cluster_interval(diff, k, start):
    """按指令分层、起点整簇重抽的 95% 区间（见模块开头）。簇 = 这批回合里出现过的 (指令, 起点)。"""
    diff, k, start = np.asarray(diff, float), np.asarray(k), np.asarray(start)
    rng, num, den = np.random.default_rng(SEED), np.zeros(BOOT), np.zeros(BOOT)
    for i in np.unique(k):
        u = np.unique(start[k == i])
        total = np.array([diff[(k == i) & (start == s)].sum() for s in u])
        count = np.array([np.sum((k == i) & (start == s)) for s in u])
        pick = rng.integers(0, len(u), (BOOT, len(u)))
        num += total[pick].sum(1)
        den += count[pick].sum(1)
    return [float(x) for x in np.quantile(num / den, [0.025, 0.975])]


def paired(rows, a, b):
    """a − b 在稳定区间 0/1 上的配对比较；lag = 两边都按时报的回合里 b 的首报步 − a 的首报步（正 = a 早）。"""
    x, y = (np.array([r["scores"][n]["stable"] for r in rows], int) for n in (a, b))
    lag = [r["scores"][b]["r"] - r["scores"][a]["r"] for r in rows if r["scores"][a]["on_time"] and r["scores"][b]["on_time"]]
    win, lose = int(np.sum(x > y)), int(np.sum(x < y))
    return {"n": len(rows), "diff": float((x - y).mean()), "ci": cluster_interval(x - y, [r["k"] for r in rows], [r["start"] for r in rows]),
            "win": win, "lose": lose, "p": mcnemar_exact(win, lose), "joint": len(lag), "lag_median": float(np.median(lag)) if lag else None}


def verdict(main, b):
    """通过 = 主差的 95% 下界 > 10 个百分点，并且规则乙的报出率（按时）≥ 95%。main = paired(乙, 连续 10 步)，b = summary(乙)。"""
    low, rate = main["ci"][0] > 0.10, b["on_time"] / b["n"] >= 0.95
    return {"lower_bound_ok": bool(low), "report_rate_ok": bool(rate), "passed": bool(low and rate)}


if __name__ == "__main__":
    assert abs(cluster_interval([1, 0] * 50, [1] * 100, np.repeat(np.arange(25), 4))[0] - 0.5) < 1e-9     # 每簇一样，区间收成一点
    print("放稳确认的评分自检通过（手算的例子见 tests/test_confirm.py）")
