"""合成数据核对：在线的三个判断（经真正的 run_chain → run_episode → 中间层）与离线首报（confirm_rules、confirm_score）逐回合相同。

    python -m cerebel.evaluation.handoff_synth --n 24000 --jobs 24 --out runs/gen2_handoff/synth.json

每个合成回合有 320 步：碗的位置、目标标记点的位置、谓词、夹爪命令各自给定（谓词与几何互不相关，规则乙若偷看谓词就会露馅）。
在线只走到报出或第 300 步；离线在 320 步的完整数组上查，首报晚于 300 的在线应当没报（超时）。策略是假的：第一次采样就给出全部命令。
回合的种类（kind = 编号 % 10）：
  0～4  随机：各项按不同的持续时间随机切换，含零命令、恰好在边界上的位置
  5     三支都不报
  6     某一支恰好在第 300 步报出         7  某一支要到第 301 步才报（在线超时）
  8     某一支先累计到只差一步就断开，再从头数          9  反复断开几次之后才报
6～9 轮流针对三支。
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cerebel.config import Config
from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.envs.libero.specs import JOINTS, OBJECTS, SITES
from cerebel.evaluation import confirm_score as cs
from cerebel.evaluation import handoff as run
from cerebel.evaluation import handoff_design as ho
from cerebel.evaluation.confirm_rules import MAJORITY, REGION, WINDOW, rule_b
from cerebel.protocols import StateSpec
from cerebel.runtime import MAX_INSTR_STEPS, StallDetector

T = 320                                                             # 合成回合的长度
GOALS = {ho.CHAINS["S"][0]: [["on", "akita_black_bowl_1", "flat_stove_1_cook_region"]],
         ho.CHAINS["D"][0]: [["in", "akita_black_bowl_1", "wooden_cabinet_1_top_region"]], ho.STOVE: [["turnon", "flat_stove_1"]]}
SPEC = StateSpec(objects=tuple(OBJECTS), sites=tuple(SITES), joints=tuple(JOINTS), joint_kinds=("slide",) * 3 + ("hinge",))
ARMS = tuple(ho.HOLDS)


def runs(rng, n, p, stay):
    """n 个 0/1：每段的长度服从几何分布（平均 stay 步），每段以概率 p 为 1。"""
    out = []
    while len(out) < n:
        out += [rng.random() < p] * int(rng.geometric(1 / stay))
    return np.array(out[:n], bool)


def positions(rng, inside, site):
    """按 I(j) 造碗相对目标的位置：成立的在区域里；不成立的至少一个轴出界，三分之一恰好落在边界上（严格不等，算出界）。"""
    lo, hi = (np.array(x) for x in REGION[site])
    d = lo + (hi - lo) * rng.uniform(0.001, 0.999, (len(inside), 3))
    for j in np.flatnonzero(~inside):
        ax, up = rng.integers(3), rng.random() < 0.5
        d[j, ax] = (hi if up else lo)[ax] + (0 if rng.random() < 1 / 3 else rng.uniform(0.001, 0.3)) * (1 if up else -1)
    return d


def cond_to_inputs(cond):
    """想要的 C(j)（下标 0 = 第 1 步）→ 夹爪命令：区域一直成立，C 只由命令决定（j < WINDOW − 1 时 C 本来就不成立）。"""
    return np.where(cond, -1.0, 1.0)


def episode(i, seed=20261226):
    """第 i 个合成回合 → {chain, site, bowl [T+1, 3], target [T+1, 3], pred [T], grip [T], kind, aim}。"""
    rng = np.random.default_rng([seed, i])
    kind, aim, chain = i % 10, ARMS[i // 10 % 3], "SD"[i // 30 % 2]
    site = GOALS[ho.CHAINS[chain][0]][0][2]
    n = ho.HOLDS[aim]
    inside = runs(rng, T + 1, rng.uniform(0.3, 1), rng.choice([1.5, 4, 15, 60]))
    pred = runs(rng, T, rng.uniform(0.2, 1), rng.choice([3, 8, 15, 60]))
    grip = np.where(runs(rng, T, rng.uniform(0.3, 1), rng.choice([4, 15, 60])), -rng.choice([1.0, 0.25, 1e-3]), rng.choice([1.0, 0.0, 1e-3], T))
    if kind >= 5:                                                   # 定向的：先把每一项都压到报不出来，再按需要放开 aim 那一支
        pred, cond = np.zeros(T, bool), np.zeros(T, bool)
        for a in (pred, cond):                                      # 零星成立几步，都不够长
            for s in rng.integers(0, 270, 6):
                a[s:s + rng.integers(1, 5)] = True
            c = 0
            for j in range(T):                                      # 相邻的短段可能连成长段：满 8 步就断开
                c = c + 1 if a[j] else 0
                if c == 8:
                    a[j], c = False, 0
        a = cond if aim == "b" else pred
        if kind in (6, 7):
            r = MAX_INSTR_STEPS + (kind == 7)                       # 恰好在第 r 步报出：前一步断开，之后一直成立
            a[r - n - 1], a[r - n:] = False, True
        elif kind in (8, 9):
            s = int(rng.integers(20, 60))
            for _ in range(1 if kind == 8 else int(rng.integers(2, 5))):      # 只差一步就断开
                a[s - 1], a[s:s + n - 1], a[s + n - 1] = False, True, False
                s += n + int(rng.integers(0, 12))
            a[s - 1], a[s:s + n + 5] = False, True
        grip = cond_to_inputs(cond)
        inside = np.ones(T + 1, bool)
        if kind == 5:                                               # 几何上也凑不满
            inside = np.resize([True] * (MAJORITY - 1) + [False] * (WINDOW - MAJORITY + 1), T + 1)
    target = rng.uniform(-0.5, 1.2, 3) + np.cumsum(rng.normal(0, 1e-3, (T + 1, 3)), axis=0)      # 目标标记点也在动
    return {"chain": chain, "site": site, "bowl": target + positions(rng, inside, site), "target": target, "pred": pred, "grip": grip.astype(np.float32),
            "kind": kind, "aim": aim}


class FakeScene:
    """按给定的数组一步步放出来的假场景，满足 run_chain 用到的接口。checks 记下查过哪些谓词。"""
    settle_steps = 10
    control_spec = LIBERO_OSC_ACTIONS                               # 与策略动作空间相同：命令原样透传
    state_spec = SPEC

    def __init__(self, ep, goals=GOALS):
        self.ep, self.first = ep, goals[ho.CHAINS[ep["chain"]][0]]
        self.i_obj, self.i_site = OBJECTS.index(self.first[0][1]), SITES.index(self.first[0][2])
        self.base = {"obj_pos": np.zeros((4, 3)), "obj_quat": np.tile([0, 0, 0, 1.0], (4, 1)), "site_pos": np.zeros((7, 3)), "fixture_qpos": np.zeros(4),
                     "eef_pos": np.zeros(3), "eef_quat": np.array([0, 0, 0, 1.0]), "gripper_qpos": np.array([0.04, -0.04])}
        self.cmds, self.checks = [], []

    def _state(self):
        obj, site = self.base["obj_pos"].copy(), self.base["site_pos"].copy()
        obj[self.i_obj], site[self.i_site] = self.ep["bowl"][self.t], self.ep["target"][self.t]
        return dict(self.base, obj_pos=obj, site_pos=site)

    def reset(self, init=None, seed=None, fixtures=None):
        self.t = 0
        return self._state()

    def step(self, cmd):
        self.cmds.append(float(cmd[-1]))
        self.t += 1
        return self._state()

    def check(self, goal):
        self.checks.append((self.t, goal[0][0]))
        return bool(self.ep["pred"][self.t - 1]) if goal == self.first else False


class FakePolicy:
    """第一次采样就给出整个回合的动作：只有夹爪那一维有值。"""

    def __init__(self, grip):
        import torch
        a = np.zeros((1, len(grip), 7), np.float32)
        a[0, :, -1] = grip
        self.action = torch.from_numpy(a)

    def predict_action(self, obs, generator=None):
        return {"action": self.action}


def fake_kit(grip):
    import torch
    return run.Kit(FakePolicy(grip), Config(), lambda t: torch.zeros(512), None, GOALS, {}, LIBERO_OSC_ACTIONS)


def online(ep, arm):
    """→ (报出步或 None, 走了几步, 结束原因, 场景)。"""
    scene = FakeScene(ep)
    out = run.run_chain(scene, fake_kit(ep["grip"]), ep["chain"], arm, 0, None, second=False, stall=StallDetector(window=10 ** 9))
    return out["r"], out["steps"], out["finish"], scene


def offline(ep):
    """完整数组上的离线首报：规则乙用 confirm_rules，查谓词的两支用 confirm_score。"""
    rec = {"meta": {"object": OBJECTS[0], "site": ep["site"], "state_objects": [OBJECTS[0]], "state_sites": [ep["site"]]},
           "state_gripper_qpos": np.tile([0.04, -0.04], (T + 1, 1)), "state_obj_pos": ep["bowl"][:, None], "state_site_pos": ep["target"][:, None],
           "action_cmd": np.repeat(ep["grip"][:, None].astype(np.float64), 7, axis=1), "pred": ep["pred"]}
    return {"p10": cs.predicate_run(rec, 10), "p20": cs.predicate_run(rec, 20), "b": rule_b(cs.observe(rec))}


def broke_before(ep, arm, r):
    """报出之前有没有累计过又断开（条件成立过、又不成立）。"""
    if arm == "b":
        from cerebel.evaluation.confirm_rules import Observables, inside
        I = inside(Observables(ep["site"], ep["bowl"], ep["target"], np.full(T + 1, 0.08), ep["grip"].astype(float)))
        c = np.array([j >= WINDOW - 1 and I[j - WINDOW + 1:j + 1].sum() >= MAJORITY and ep["grip"][j - 1] < 0 for j in range(1, T + 1)])
    else:
        c = ep["pred"]
    return bool(np.any(c[:r - ho.HOLDS[arm]]))


def check(ids):
    """核对一批合成回合 → (每支各种情形的个数, 不同的列表)。"""
    n = {a: dict.fromkeys(("episodes", "reported", "never", "at_300", "after_300", "broke_then_reported"), 0) for a in ARMS}
    bad = []
    for i in ids:
        ep = episode(i)
        want = offline(ep)
        for a in ARMS:
            r, steps, finish, _ = online(ep, a)
            w, c = want[a], n[a]
            late = w is not None and w > MAX_INSTR_STEPS
            expect = (None, MAX_INSTR_STEPS, "timeout") if w is None or late else (w, w, "plan_complete")
            if (r, steps, finish) != expect:
                bad.append([i, a, w, r, steps, finish])
            c["episodes"] += 1
            c["reported"] += r is not None
            c["never"] += w is None
            c["at_300"] += r == MAX_INSTR_STEPS
            c["after_300"] += late
            c["broke_then_reported"] += r is not None and broke_before(ep, a, r)
    return n, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description="小闭环的合成数据核对")
    ap.add_argument("--n", type=int, default=24000)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.out and Path(a.out).exists():
        raise SystemExit(f"{a.out} 已存在，不覆盖")
    parts = [range(k, a.n, a.jobs) for k in range(a.jobs)]
    if a.jobs == 1:
        res = [check(p) for p in parts]
    else:
        with ProcessPoolExecutor(a.jobs) as ex:
            res = list(ex.map(check, parts))
    total = {arm: {k: sum(n[arm][k] for n, _ in res) for k in res[0][0][arm]} for arm in ARMS}
    bad = [x for _, b in res for x in b]
    for arm, c in total.items():
        print(ho.NAMES[arm], "：", "，".join(f"{k} {v}" for k, v in c.items()))
    print(f"{a.n} 个合成回合 × 3 支，在线与离线不同的 {len(bad)} 个", bad[:5])
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"n": a.n, "counts": total, "different": bad}, ensure_ascii=False, indent=1))
    if bad:
        raise SystemExit(1)
    return total


if __name__ == "__main__":
    main()
