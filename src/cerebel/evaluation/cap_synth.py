"""移位时给"保持朝向"的力气封顶 · 合成检查和假批次（设计见 docs/gen2/reposition_cap.md 第 3～6 节），不开仿真。

    python -m cerebel.evaluation.cap_synth
假场景的手照命令走，另外每步被带歪一点（剧本给），所以移位时会攒出朝向误差；策略发随机小数，两件事的谓词按剧本真假。用真的移位器子类、中间层和运行循环。
"""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import Config
from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.envs.libero.specs import JOINTS, OBJECTS, SITES
from cerebel.evaluation import cap
from cerebel.evaluation import cap_design as cd
from cerebel.evaluation import cap_stats as cs
from cerebel.evaluation.handoff import Kit, policy_row
from cerebel.evaluation.pickwait_synth import Policy, World
from cerebel.evaluation.pickwait_synth import Script as Base
from cerebel.runtime import MAX_INSTR_STEPS, REGION_K, REGION_MIN, Repositioner

STOVE = cd.TEXTS[cd.SECOND]
REGION = {"pos_mean": [0.25, 0.1, 1.05], "rms_radius": 0.012, "quat_mean_xyzw": [0, 0, np.sin(0.15), np.cos(0.15)]}


class Script(Base):
    """第 t 步：第一、二件事的谓词；手被带歪多少（弧度，绕 y）、往外拖多少（米，沿 x）。"""

    def __init__(self, one=30, two=None, bend=lambda t: 0.0, drag=lambda t: 0.0):
        super().__init__()
        self.one, self.two, self.bend, self.drag = one, two, bend, drag


class Bent(World):
    def reset(self, init=None, seed=None, fixtures=None):
        return super().reset(init, seed)

    def step(self, cmd):
        self.t += 1
        self.p = self.p + np.clip(cmd[:3], -1, 1) * 0.05 * 0.8 + [self.sc.drag(self.t), 0, 0]
        self.R = Rotation.from_rotvec([0, self.sc.bend(self.t), 0]) * Rotation.from_rotvec(np.asarray(cmd[3:6], float) * 0.5 * 0.8) * self.R
        self.last = np.asarray(cmd[3:6], float) * 0.5
        return self._state()

    def check(self, goal):
        a = self.sc.two if goal == "second" else self.sc.one
        return a is not None and self.t >= a


class SynLog:
    """假场景的逐步记录：CapLog（正式批那一种）的全部项目，读不到的填 0。"""

    def __init__(self, world):
        self.world, self.rows = world, {}

    def _put(self, **kw):
        for k, v in kw.items():
            self.rows.setdefault(k, []).append(np.array(v))

    def start(self, state):
        self._put(**{f"state_{k}": v for k, v in state.items()})

    def before_step(self, issued, cmd):
        R = self.world.R.as_matrix()
        self._put(action_policy=policy_row(issued), action_cmd=np.array(cmd, dtype=np.float64), cap_ee_ori=R, cap_goal_ori=Rotation.from_rotvec(np.asarray(cmd[3:6], float) * 0.5).as_matrix() @ R, **{k: np.int8(issued[k]) for k in ("segment", "actor", "phase")})

    def after_step(self, state, check1, check2):
        self._put(pred=bool(check1()), pred2=bool(check2()), **{f"state_{k}": v for k, v in state.items()})

    def record(self, meta):
        rec = {k: np.array(v) for k, v in self.rows.items()}
        T = len(rec["action_cmd"])
        rec.update(flat=np.zeros((T + 1, 79)), goal_pos=np.zeros((T, 3)), goal_ori=np.zeros((T, 3, 3)), gripper_action=np.ones((T, 2)), pred_obj_pos=np.zeros((T, 3)), pred_site_pos=np.zeros((T, 3)), pred_site_mat=np.zeros((T, 3, 3)), contact_bodies=np.array(["table"]), contact_class=np.array(["table"]),
                   contact_mask=np.zeros((T, 1), np.uint32), gripper_action_start=np.zeros(2), fixture_names=np.array(["台子"]), fixture_pos=np.zeros((1, 3)), fixture_quat=np.zeros((1, 4)), cap_q=np.zeros((T, 7)), cap_limit=np.zeros((T, 2, 2)), cap_contact_step=np.zeros(0, int), cap_contact_body=np.zeros((0, 2), np.int16),
                   cap_contact_force=np.zeros(0), cap_contact_subs=np.zeros(0, np.int16), cap_bodies=np.array(["table", "robot0_link5"]))
        rec["meta"] = json.loads(json.dumps(dict(meta, state_objects=list(OBJECTS), state_sites=list(SITES), joints=list(JOINTS), missing=[], start_pred=[False, False], tau=None)))
        return rec


def play(sc, way, seed=0, task=None):
    import torch
    world, cfg = Bent(sc), Config()
    task = task or {"group": "syn", "first": 1, "way": way, "episode": 0, "start": 0, "seed": seed, "offset": cd.OFFSET, "file": "x"}
    t1 = cd.TEXTS[task["first"]]
    kit = Kit(Policy(world, cfg.n_action_steps), cfg, lambda t: torch.zeros(512), None, {t1: "first", STOVE: "second"}, {STOVE: REGION, t1: REGION}, LIBERO_OSC_ACTIONS)
    log = SynLog(world)
    r = cap.run_chain(world, kit, t1, STOVE, task["seed"], None, None, way, log)
    return log.record({**r, **{k: v for k, v in task.items() if k not in r}, "start_desc": f"init_states[{task['start']}]"})


def chance(key, i):
    """随机剧本：第一件事多数做得成；手被带歪的快慢、往外拖的快慢各不相同；第二件事多数做得成。"""
    rng = np.random.default_rng([cd.CI_SEED, *np.atleast_1d(key), i])
    one = int(rng.integers(5, 60)) if rng.random() < 0.93 else None
    bend, drag, two = rng.choice([0, 0.01, 0.05, 0.09]) * rng.uniform(0.5, 1), rng.choice([0, 0, 0.02, 0.045]) * rng.random(), int(rng.integers(150, 420)) if rng.random() < 0.9 else None
    a = 10 ** 6 if one is None else one
    return Script(one, two, bend=lambda t: bend * (t > a), drag=lambda t: drag * (t > a))


def items():
    """→ [(名称, 过不过, 看到了什么)]。"""
    out = []
    add = lambda name, checks: out.append((name, all(ok for ok, _ in checks), "；".join(("" if ok else "✗ ") + s for ok, s in checks)))
    state = lambda p, turn: {"eef_pos": np.array(p, float), "eef_quat": Rotation.from_rotvec(turn).as_quat()}
    target = np.array(REGION["pos_mean"]), np.array(REGION["quat_mean_xyzw"])

    def at(way, phase, turn):
        """移位器停在第 phase 相、手比开始时歪了 turn → (原来的命令, 这一种的命令)。"""
        got = []
        for w in ("as_is", way):
            r = cap.repositioner(w)
            r.start(state([0.1, 0, 1.2], [0, 0, 0]), *target)
            r.phase = phase
            got.append(r.action(state([0.15, 0.02, 1.2], turn)))
        return got
    deg = lambda v: float(np.degrees(np.linalg.norm(v)))
    c = []
    a, b = at("cap3", 1, [0, np.radians(2.9), 0])
    c.append((all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("dpos", "drot", "gripper")), "歪 2.9 度：和原来逐位相同"))
    a, b = at("cap3", 2, [0, np.radians(9), np.radians(-4)])
    c.append((abs(deg(b.drot) - 3) < 1e-12 and np.allclose(np.cross(a.drot, b.drot), 0, atol=1e-15) and a.drot @ b.drot > 0 and np.array_equal(a.dpos, b.dpos), "歪近 10 度：同一转轴、同一方向，正好 3 度；位置命令不变"))
    c.append((all(np.array_equal(x.drot, y.drot) for p in (0, 3) for x, y in [at("cap3", p, [0, 0.3, 0])]), "抬升、转向两相不变"))
    add("封顶 3 度", c)
    a, b = at("release", 1, [0, np.radians(9), 0])
    c = [(abs(np.linalg.norm(b.drot) - 1e-6) < 1e-18 and a.drot @ b.drot > 0, "沿原来的转轴转 1e−6 弧度")]
    a, b = at("release", 2, [0, 0, 0])
    c.append((not a.drot.any() and b.drot.tolist() == [0, 0, 1e-6], "原来恰好是 0：用 z 轴，不发 0"))
    c.append((all(np.array_equal(x.drot, y.drot) for p in (0, 3) for x, y in [at("release", p, [0, 0.3, 0])]), "抬升、转向两相不变"))
    add("松开", c)
    p = Repositioner().params()
    add("原样就是现在的移位器；两份常数相同", [(type(cap.repositioner("as_is")) is Repositioner and all(cap.repositioner(w).params() == p for w in cd.CANDIDATES), "原样不经过子类；两个候选的其余参数和默认相同"),
                                              ((p["max_speed"], p["max_rot"], p["pos_tol"], p["ang_tol"], p["max_phase_steps"], MAX_INSTR_STEPS, REGION_K, REGION_MIN) == (cs.SPEED, cs.TURN, cs.POS_TOL, cs.ANG_TOL, cs.PHASE_MAX, cs.FIRST_MAX, 3.0, 0.03), "离线重算用的常数一样")])
    bad, wrong, n, whole, late, stuck = [], [], 0, {w: 0 for w in cd.CANDIDATES}, 0, 0
    for i in range(60):
        R = {w: play(chance(0, i), w, seed=i) for w in cd.WAYS}
        bad += [(i, w, x) for w, r in R.items() if (x := cs.self_check(r, REGION))]
        for w in cd.CANDIDATES:
            g = cs.against(R[w], R["as_is"], REGION)
            n, whole[w], late = n + 1, whole[w] + g["whole"], late + (not g["whole"])
            wrong += [(i, w, g)] if g["diff"] else []
        stuck += cs.basic(R["as_is"], REGION)["stuck"]
    add("随机剧本：移位每一步、报完成、停点从 State 重算相同", [(not bad, f"60 个剧本 × 3 种，不同 {len(bad)} {bad[:2] or ''}；原样卡住 {stuck} 个")])
    add("第一条被改动的命令之前相同，从没改动过的整条相同", [(not wrong and whole["cap3"] > whole["release"] > 0 and late - (60 - whole["release"]) >= 10, f"{n} 对，不同 {len(wrong)} {wrong[:1] or ''}；整条相同的 {whole}")])
    # 选谁
    S = tuple(range(cd.STUCK_N))

    def pick(cap3, release):
        """每个候选：（救回几个, 弄坏几个）。"""
        rows = [{"way": w, "episode": e, "arrived": True, "success": (e < s) if e < cd.STUCK_N else e >= cd.STUCK_N + b} for w, (s, b) in (("cap3", cap3), ("release", release)) for e in range(cd.STUCK_N + cd.OK_N)]
        return cs.choose(rows, S)["chosen"]
    add("选谁", [([pick((12, 3), (0, 0)), pick((11, 0), (12, 3)), pick((12, 4), (11, 0))] == ["cap3", "release", None], "救回 12、弄坏 3 恰好合格；11 或 4 不合格；都不合格就停"),
                  ([pick((12, 0), (14, 0)), pick((12, 0), (15, 0)), pick((13, 0), (17, 2)), pick((12, 2), (15, 2))] == ["cap3", "release", "cap3", "release"], "都合格：松开多 2 个仍选封顶，多 3 个才选松开；弄坏的要减掉")])
    # 判据
    def pairs(d_win=0, d_lose=0, lose=(), win=()):
        P = {k: {"episode": list(range(200 if k == cd.D_CHAIN else 50)), "start": np.arange(200 if k == cd.D_CHAIN else 50) % 50} for k in (cd.D_CHAIN, *cd.OTHERS)}
        for k, v in P.items():
            v["x"], v["y"] = np.ones(len(v["start"]), int), np.ones(len(v["start"]), int)
        P[cd.D_CHAIN]["y"][:d_win], P[cd.D_CHAIN]["x"][len(P[cd.D_CHAIN]["x"]) - d_lose:] = 0, 0
        for k, m in lose:
            P[k]["x"][:m] = 0
        for k, m in win:
            P[k]["y"][:m] = 0
        return cs.tests(P)
    t = pairs(d_win=14)
    c = [(t["D"]["passed"] and (t["D"]["win"], t["D"]["lose"], round(t["D"]["diff"], 6)) == (14, 0, 0.07) and t["D"]["ci"][0] > 0, f"#4 多做成 14 个：差 +7.0，区间 {100 * t['D']['ci'][0]:.1f}～{100 * t['D']['ci'][1]:.1f}")]
    c.append((not pairs(d_win=3, d_lose=3)["D"]["passed"] and not pairs()["D"]["passed"], "一胜一负相抵、完全一样：第 1 条不过"))
    t = pairs(lose=[(2, 10)])
    c.append((t["others"]["win"] == 0 and t["others"]["lose"] == 10 and abs(t["others"]["diff"] + 10 / 450) < 1e-12 and not t["others"]["passed"], f"9 条里一条多坏 10 对：合起来 {100 * t['others']['diff']:.1f}，下界 {100 * t['others']['ci'][0]:.1f}"))
    c.append((pairs(lose=[(2, 4)])["others"]["passed"] and pairs()["others"]["passed"], "多坏 4 对：下界还在 −3 以上"))
    # 每条链里各自重抽：一条链 50 对全坏，那条链怎么抽都是 50，区间没有宽度
    t = pairs(lose=[(0, 50)])["others"]
    c.append((t["ci"] == [-50 / 450, -50 / 450], "一条链全坏：在链内重抽，区间没有宽度"))
    add("两条判据", c)
    return out


def main():
    res = items()
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
