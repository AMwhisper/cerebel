"""放完先抬手，再移位：合成检查（设计见 docs/gen2/retreat.md 第 6 节第 1 条）和给报表用的假批次，不开仿真。

    python -m cerebel.evaluation.retreat_synth
用真的 RetreatMiddle、移位器、脚本上层和运行循环；假场景沿用 C 的（手照命令走），另加一个"天花板"：从某一步起手最多比那一步高多少，用来造"没退开"。
每个回合都另用 retreat_stats.self_check 从逐步的数组重算一遍。
"""
import numpy as np

from cerebel.config import Config
from cerebel.evaluation import pickwait as pw
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_stats as ps
from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation import retreat as rr
from cerebel.evaluation import retreat_design as rd
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation.redirect_design import BOWL, SOURCES, SUPPORT
from cerebel.evaluation.redirect_synth import BODY, FULL

S = 189                                                             # 默认剧本里停满的那一步：f = 20，第 100 步说去向，第 129 步放好
Q_STAR = -0.467
far = lambda z: {"pos_mean": [0.6, 0.1, z], "rms_radius": 0.01, "quat_mean_xyzw": [0, 0, np.sin(0.3), np.cos(0.3)]}


class World(base.World):
    """lid = (第几步, f)：从那一步起，第 t 步执行完手最多比那一步高 f(t)。settle：落稳用掉几步（整回合上限 = 1000 − 它）。"""

    def __init__(self, sc, lid=None, settle=10):
        super().__init__(sc)
        self.lid, self.settle_steps = lid, settle

    def step(self, cmd):
        out = super().step(cmd)
        if self.lid and self.t == self.lid[0]:
            self.z_lid = self.p[2]
        if self.lid and self.t > self.lid[0]:
            self.p[2] = min(self.p[2], self.z_lid + self.lid[1](self.t))
            return self._state()
        return out


class SynLog(base.SynLog):
    """C 的假记录，另加 away 和手臂记录的几列。关节 4 固定不动，别的关节为 0；限位、接触都是 0。"""

    def before_step(self, now, action, cmd):
        super().before_step(now, action, cmd)
        self._put(away=np.int8(now["away"]))

    def record(self, meta):
        rec = super().record(meta)
        T = len(rec["action_cmd"])
        rec["flat"][:, 4] = -1.5
        rec.update(cap_q=rec["flat"][:-1, 1:8].copy(), cap_goal_ori=np.zeros((T, 3, 3)), cap_ee_ori=np.zeros((T, 3, 3)), cap_limit=np.zeros((T, 2, 2)), cap_contact_step=np.arange(0, T, 7), cap_contact_body=np.tile(np.array([1, 2], np.int16), (len(range(0, T, 7)), 1)),
                   cap_contact_force=np.ones(len(range(0, T, 7))), cap_contact_subs=np.ones(len(range(0, T, 7)), np.int16), cap_bodies=np.array(["世界", "手", "台子"]))
        return rec


def task_of(way, wait=80, target=5, seed=0):
    return dict(rd._task(way, target, 0, 0), wait=wait, seed=seed)


def play(sc, way="retreat", region=None, lid=None, settle=10, middle=rr.RetreatMiddle, task=None, **kw):
    """→ (结果, 记录, 起始区域)。"""
    world, task = World(sc, lid, settle), task or task_of(way, **kw)
    kit = base.kit_of(world)
    region = region or far(1.1)
    kit.regions = {**kit.regions, pd.STOVE: region}
    log = SynLog(world)
    r = rr.run_retreat(world, kit, task, None, log, middle)
    return dict(r, calls=kit.policy.calls), log.record(dict(task, **r)), region


class Stale(rr.RetreatMiddle):
    """故意写错的一个：插完 20 步不重启移位器，接着用停满那一刻启动的那次。"""

    def _leave(self):
        self.repositioner.start, keep = lambda *a: True, self.repositioner.start
        ev = super()._leave()
        self.repositioner.start = keep
        return ev


OK5 = {5: base.late(120), 8: base.late(S + 40)}                     # 第 120 步起碗在柜顶；移位走完以后炉子才开


def items():
    """→ [(名称, 过不过, 看到了什么)]。"""
    out, checked = [], []

    def run(sc=None, **kw):
        r, rec, region = play(sc or base.Script(preds=OK5), **kw)
        checked.append(rt.self_check(rec, region))
        return r, rec, rt.replay(rec, region)

    def add(name, checks):
        out.append((name, all(ok for ok, _ in checks), "；".join(("" if ok else "✗ ") + s for ok, s in checks)))
    z = lambda rec: rec["state_eef_pos"][:, 2]

    r, rec, x = run()
    k = x["phase"]
    add("退开：升够就移位", [(x["s"] == S and rec["away"][S:S + 20].tolist() == list(range(1, 21)) and not rec["away"][:S].any() and not rec["away"][S + 20:].any(), f"第 {S} 步停满，接着插第 1～20 步"),
                               (abs(z(rec)[S + 20] - z(rec)[S] - 0.06) < 1e-9 and np.abs(rec["state_eef_pos"][S:S + 21, :2] - rec["state_eef_pos"][S, :2]).max() < 1e-9, "净升 6.0 厘米，水平没动"),
                               (np.abs(z(rec)[S + 3:S + 21] - z(rec)[S] - 0.06).max() < 1e-9, "目标只记一次：到了就停在那里，不越抬越高"),
                               ((rec["action_cmd"][S:S + 20, -1] == -1).all() and not rec["action_cmd"][S, 3:6].any(), "爪张着；第一步转动恰好是 0"),
                               (rec["phase"][S + 20] >= 0 and len(k) > 3 and r["finish"] == "plan_complete" and r["start_checks"][0]["steps"] == len(k), f"第 21 步起移位 {len(k)} 步，再打开炉子，走完")])

    # 移位器从插完那一刻的位姿启动：起始区域低于手，移位一步都不抬，直接平移
    low = far(0.8)
    r, rec, x = run(region=low)
    flat = np.flatnonzero(rec["phase"] == 1)
    _, old, x0 = run(region=low, way="as_is")
    flat0 = np.flatnonzero(old["phase"] == 1)
    c = [((x["phase"] == 0).sum() == (x0["phase"] == 0).sum() == 0 and len(flat) > 3 and np.abs(z(rec)[flat + 1] - z(rec)[S] - 0.06).max() < 1e-9, "平移全程都比停满时高 6.0 厘米"), (np.abs(z(old)[flat0 + 1] - z(old)[S]).max() < 1e-9, "原样那一支就在停满时的高度平移")]
    _, bad, region = play(base.Script(preds=OK5), region=low, middle=Stale)
    said = rt.self_check(bad, region)
    fell = z(bad)[np.flatnonzero(bad["phase"] == 1) + 1].min() - z(bad)[S]
    c.append((fell < 0.001 and any("移位的命令" in y for y in said), f"故意不重启的坏版本：平移时又降回去（只比停满时高 {100 * fell:.1f} 厘米），离线重算查得出来"))
    add("移位器从插完时的位姿重新启动", c)

    c = []
    for lid, want in ((0.0501, True), (0.0499, False)):
        r, rec, x = run(region=low, lid=(S, lambda t, v=lid: v))
        ok = (r["finish"] == "plan_complete" and x["clear"]) if want else (r["finish"] == rt.GAVE_UP and r["steps"] == S + 20 and x["clear"] is False and not (rec["phase"] >= 0).any() and rec["action_cmd"][-1, -1] == -1 and r["marks"][-1]["info"]["why"] == rd.NOT_CLEAR)
        c.append((ok, f"净升 {100 * lid:.2f} 厘米：" + ("照常移位" if want else "第 20 步停住交还，爪张着，没有移位，回合结束")))
    r, rec, x = run(region=low, lid=(S, lambda t: 0.06 if t < S + 20 else 0.049))
    c.append((r["finish"] == rt.GAVE_UP and max(z(rec)[S:]) - z(rec)[S] > 0.05, "中间升到过 6 厘米、第 20 步又只剩 4.9：仍算没退开"))
    r, rec, x = run(region=low, way="wait", lid=(S, lambda t: 0.0))
    c.append((r["finish"] == "plan_complete" and x["clear"] is None, "多等那一支不看升没升"))
    add("差一点就停住交还", c)

    r, rec, x = run(region=low, way="wait")
    add("多等：目标不变，照常移位", [(rec["away"][S:S + 20].tolist() == list(range(1, 21)) and np.abs(rec["state_eef_pos"][S:S + 21] - rec["state_eef_pos"][S]).max() < 1e-9 and np.abs(rec["action_cmd"][S:S + 20, :3]).max() < 1e-9, "20 步里手没动"), (x["move"] > 3 and r["finish"] == "plan_complete", f"之后移位 {x['move']} 步，走完")])

    # 要不要移位只在停满时查一次
    p = old["state_eef_pos"][S]
    near = {"pos_mean": (p + [0, 0, 0.07]).tolist(), "rms_radius": 0.01, "quat_mean_xyzw": [0, 0, np.sin(0.3), np.cos(0.3)]}
    r, rec, x = run(region=near)
    d = np.linalg.norm(rec["state_eef_pos"][S + 20] - near["pos_mean"])
    add("要不要移位只查一次", [(x["outside"] and d < 0.03 and x["move"] > 0 and len(r["start_checks"]) == 1 and r["start_checks"][0]["step"] == S, f"停满时离起始区域 7 厘米，抬完只剩 {100 * d:.0f} 厘米（阈值 3 厘米）：照样移位，只查过第 {S} 步那一次")])

    inside = dict(near, pos_mean=p.tolist())
    got = {w: run(region=inside, way=w) for w in rd.ORDER}
    n, _, d1 = rt.against(got["retreat"][1], got["as_is"][1], inside)
    _, whole, d2 = rt.against(got["wait"][1], got["as_is"][1], inside)
    add("不用移位的什么都不插", [(whole and not d1 and not d2 and not got["retreat"][1]["away"].any() and got["retreat"][0]["inserts"] == [] and got["retreat"][2]["move"] == 0, f"三支从头到尾逐位相同（{n} 步）")])

    # 整回合上限
    c = []
    for settle, where, seg in ((1000 - (S + 11), "插到第 11 步", "插"), (1000 - (S + 25), "移位第 5 步", "移位"), (1000 - (S + 60), "开炉子", "开炉子")):
        r, rec, region = play(base.Script(preds=OK5 | {8: lambda t: False}), settle=settle)
        checked.append(rt.self_check(rec, region))
        row = rt.row_of(rec, region, Q_STAR)
        c.append((r["finish"] == "max_total_steps" and r["steps"] == 1000 - settle and row["limit"] == seg and row["lost"] is False and not row["whole"], f"{where}到上限：停在第 {1000 - settle} 步，写明原因和哪一段"))
    r, rec, x = run(base.Script(up=lambda t: 0.05 * (t >= 300), preds={5: base.late(720), 8: lambda t: False}), wait=200)
    c.append((r["steps"] == 990 and r["finish"] == "max_total_steps", "990 步就停"))
    r, rec, x = run(base.Script(up=lambda t: 0.05 * (t >= 300), preds={5: base.late(720), 8: lambda t: False}), wait=200, lid=(789, lambda t: 0.0), region=low)
    c.append((x["s"] == 789 and r["finish"] == rt.GAVE_UP, "没到上限、又没退开：按没退开交还"))
    add("到上限就停", c)

    # 随机流、步数
    import torch
    start = pw.digest(torch.Generator().manual_seed(2_000_007).get_state().numpy())
    got = {w: play(base.Script(preds=OK5), way=w, seed=7) for w in rd.ORDER}
    noise = {w: rt.late_noise(rec, S) for w, (_, rec, _) in got.items()}
    m = min(map(len, noise.values()))
    c = [(all(v[0] == start for v in noise.values()) and m > 0, "说打开炉子那一步重设成回合种子加 2,000,000，插完以后第一次采样用的还是它"), (all(v[:m] == noise["as_is"][:m] for v in noise.values()), "三支开炉子的噪声相同"), (not any(S <= t < S + 20 + rt.replay(got[w][1], got[w][2])["move"] for w in ("retreat", "wait") for t in got[w][0]["calls"]), "插和移位时没有调用策略")]
    r, rec, x = run(base.Script(preds={5: base.late(120)}))
    c.append((r["finish"] == "handback:timeout" and r["steps"] == S + 20 + x["move"] + 300, "插的 20 步不算进开炉子的 300 步"))
    r, rec, x = run(base.Script(preds={5: base.late(120), 8: base.late(0)}))
    c.append((x["r2"] == S + 20 + x["move"] + 10, "插的时候炉子的谓词一直是真的，也不会算进完成"))
    add("插的 20 步不取随机数、不问炉子、不算步数", c)

    # 前缀
    c, n = [], 0
    for i in range(30):
        g = {w: play(base.chance(i), way=w, seed=i, target=SOURCES[i % 3]) for w in rd.ORDER}
        for w in ("retreat", "wait"):
            n += 1
            c += rt.against(g[w][1], g["as_is"][1], g[w][2])[2]
    add("到停满为止逐位相同", [(not c, f"30 个随机剧本 × 2，共 {n} 对，不同 {len(c)}")])

    # 原样就是 C 的中间层
    c = 0
    for i in range(20):
        sc, k = base.chance(500 + i), SOURCES[i % 3]
        a, b = play(sc, way="as_is", seed=i, target=k, region=base.FAR[pd.STOVE])[1], base.play(sc, target=k, seed=i)[1]
        a["flat"][:, 4] = 0
        c += bool(ps.whole_diff(a, b)[1])
    add("原样和 C 的中间层相同", [(not c, f"20 个随机剧本，不同 {c}")])

    for i in range(90):                                             # 剧本、天花板、起始区域都随机
        rng = np.random.default_rng([20261231, i])
        lid = (int(rng.integers(100, 400)), lambda t, v=float(rng.uniform(0, 0.12)): v) if rng.random() < 0.5 else None
        run(base.chance(1000 + i), way=rd.ORDER[i % 3], target=SOURCES[i % 2], seed=i, lid=lid, region=far(float(rng.uniform(0.6, 1.3))))
    wrong = [y for y in checked if y]
    add("每个回合从逐步的数组重算，都对得上", [(not wrong, f"{len(checked)} 个回合，不同 {len(wrong)} {wrong[:2] or ''}")])
    return out


# ======================================================================
# 假批次
# ======================================================================
def fake_record(t):
    """清单里的一项 → 一个假记录。同编号、同去向的几支到停满为止逐位相同，之后各走各的：碗在移位里掉、没退开、开炉子没做成，都是编的。"""
    i, k, w = t["episode"], t["target"], t["way"]
    same, own = np.random.default_rng([191, i, k]), np.random.default_rng([192, i, k, rd.ORDER.index(w)])
    never, f = same.random() < 0.06, int(same.integers(12, 40))
    good, goal = same.random() < 0.92, f + 80 + int(same.integers(15, 60))
    r = goal + 9
    s = r + 60
    gone = same.random() < 0.05                                     # 停满之前碗就不在位了
    lose = {"as_is": 0.3, "wait": 0.25, "retreat": 0.05}[w] if k == rd.CABINET else 0.02
    drop = s + int(own.integers(3, 45)) if own.random() < lose else 10 ** 6
    blink = s + int(own.integers(3, 30)) if own.random() < 0.08 else 10 ** 6
    late, stove = s + 200 if own.random() < 0.06 else 10 ** 6, own.random() < 0.95
    reach = good and not never                                      # 走得到停满；走不到的几支整条相同，什么都不能另改
    if not reach:
        drop = blink = late = 10 ** 6
        stove = False
    on = lambda x: good and x >= goal and not (gone and x > r + 20) and x < min(drop, late) and x != blink
    sc = base.Script(up=lambda x: 0.05 * (x >= f), grip=lambda x: -1.0 if never or x < 5 else 1.0, preds={k: on, 8: lambda x: stove and x > s + 60})
    lid = (s, lambda x, v=(0.03 if own.random() < 0.1 else 0.2): v) if reach else None
    _, rec, _ = play(sc, region=base.FAR[pd.STOVE], lid=lid, task=t)
    T, m = len(rec["action_cmd"]), rec["contact_mask"]
    if reach:                                                       # 放手，落在目标上；有的在移位里又碰上
        m[r - 1:] = 0
        m[r - 1:, next(j for j, (b, c) in enumerate(BODY.items()) if (c if SUPPORT[k][0] == "class" else b) == SUPPORT[k][1])] = 1
        if T > s:
            hit = np.arange(s, T)[own.random(T - s) < 0.04]
            m[hit, 0] = FULL
            rec["flat"][s + 1:, 4] += np.where(own.random(T - s) < 0.03, 1.2, 0)
            rec["cap_limit"][s:, 0, 1] = own.random(T - s) * (own.random() < 0.1)
            rec["state_obj_pos"][min(drop, T):, 0, 2] -= 0.21
    rec["cap_q"] = rec["flat"][:-1, 1:8].copy()
    for y in rec["meta"]["samples"]:
        y["hist"] = rs.history_digest(rec, y["step"])
    rec["fixture_pos"][:] = 0.01 * i
    return rec


def main():
    res = items()
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    assert Config().n_action_steps and BOWL
    main()
