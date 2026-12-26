"""小闭环"放碗后换指令"：规则乙的在线写法、分段的接线、统计和报表、入口的拒绝。全部是合成数据和假场景，不需要 LIBERO。

    python tests/test_handoff.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_handoff.py

真场景上的接线（移位、逐步记录、开关记录器）在 tests/test_handoff_scene.py；24,000 个合成回合的核对用 python -m cerebel.evaluation.handoff_synth。
"""
import hashlib
import inspect
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from cerebel.config import Config
from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.envs.libero.specs import SPLIT_INSTRUCTIONS
from cerebel.evaluation import confirm_rules as cr
from cerebel.evaluation import handoff as run
from cerebel.evaluation import handoff_design as hd
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import handoff_synth as syn
from cerebel.evaluation.confirm_online import RuleBOnline
from cerebel.evaluation.follow import signflip_exact
from cerebel.runtime import Repositioner

ROOT = Path(__file__).resolve().parents[1]
S1, S2 = hd.CHAINS["S"]
HOME = np.array([0.0, 0.0, 0.30])                                   # 第二段起始区域的中心


def raises(kind, f, *a, **k):
    try:
        f(*a, **k)
    except kind as e:
        return str(e)
    raise AssertionError(f"应当报 {kind.__name__}")


# ---------------------------------------------------------------- 设计里写死的数
def test_design_text_untouched():                                  # 设计稿原文在专题文件的开头，一个字节都没动
    raw = (ROOT / hd.DESIGN).read_bytes()
    assert hashlib.sha256(raw[:hd.DESIGN_BYTES]).hexdigest() == hd.DESIGN_SHA256


def test_design_numbers():
    assert hd.CHAINS["D"][0] == SPLIT_INSTRUCTIONS[1] and hd.PHASES == Repositioner.PHASES and hd.HOLDS == {"p10": 10, "p20": 20, "b": 12}
    n = {b: [sum(t["group"] == "steps" for t in hd.tasks(b)), sum(t["group"] != "steps" for t in hd.tasks(b))] for b in hd.BATCHES}
    assert n == {"check": [120, 30], "baseline": [40, 10], "formal": [1200, 0], "noise": [100, 0]}
    seeds = lambda b, c: {t["seed"] for t in hd.tasks(b) if t["chain"] == c}
    assert (min(seeds("check", "S")), max(seeds("check", "D"))) == (1000, 4019) and (min(seeds("baseline", "S")), max(seeds("baseline", "D"))) == (31000, 34019)
    assert (min(seeds("formal", "S")), max(seeds("formal", "S")), min(seeds("formal", "D")), max(seeds("formal", "D"))) == (51000, 51199, 54000, 54199)
    assert all(t["start"] == t["episode"] % 50 for t in hd.tasks("formal")) and {t["arm"] for t in hd.tasks("baseline") + hd.tasks("noise")} == {"p10"}
    assert {t["offset"] for t in hd.tasks("noise")} == {2_000_000} and not any(t["second"] for t in hd.tasks("check"))
    assert len({t["file"] for b in hd.BATCHES for t in hd.tasks(b)}) == 1200 + 30 + 10      # 同一批里文件名不重复


def test_unapproved_batches_refuse():                              # 正式批、噪声诊断不带开关就拒绝，主进程和工作进程都拦
    for batch in ("formal", "noise"):
        had = (ROOT / "runs/gen2_handoff" / batch).exists()          # 批准之后跑过的，目录已经在
        for cmd in (["run", batch], ["worker", batch, "0", "1"]):
            p = subprocess.run([sys.executable, "scripts/gen2_handoff.py", *cmd], cwd=ROOT, capture_output=True, text=True)
            assert p.returncode != 0 and "没有批准" in p.stderr, (cmd, p.stderr)
        assert (ROOT / "runs/gen2_handoff" / batch).exists() == had      # 拒绝时没有建目录


# ---------------------------------------------------------------- 规则乙的在线写法
def test_rule_b_sees_only_four_things():
    assert list(inspect.signature(RuleBOnline.__init__).parameters) == ["self", "site", "bowl", "target"]
    assert list(inspect.signature(RuleBOnline.push).parameters) == ["self", "bowl", "target", "grip"]
    z = np.zeros(3)
    r = RuleBOnline(syn.GOALS[S1][0][2], z, z)
    raises(ValueError, RuleBOnline, "别的地方", z, z)
    raises(TypeError, r.push, z, z, True)                           # 谓词
    raises(TypeError, r.push, np.array([True, False, True]), z, -1.0)
    raises(TypeError, r.push, z, np.eye(3), -1.0)                   # 谓词读到的朝向矩阵
    raises(TypeError, r.push, np.zeros(3, np.uint32), z, -1.0)      # 接触掩码
    raises(TypeError, r.push, {"pred": True}, z, -1.0)
    raises(TypeError, r.push, z, z, np.array([-1.0]))
    assert r.j == 0                                                 # 被拒绝的都没有计入
    r.push(z, z, np.float32(-1))                                    # 命令的最后一维就是这种标量


def test_rule_b_never_asks_predicate():
    """第一段里乙这一支一次都不查谓词；谓词随便换，报出步不变；它收到的命令就是交给场景的那一个。"""
    seen = 0
    for i in range(30):
        ep = syn.episode(i)
        r, steps, _, scene = syn.online(ep, "b")
        assert not scene.checks, scene.checks[:3]
        for flip in (np.zeros(syn.T, bool), np.ones(syn.T, bool), ~ep["pred"]):
            assert syn.online(dict(ep, pred=flip), "b")[:3] == (r, steps, "plan_complete" if r else "timeout")
        seen += r is not None
        assert syn.online(ep, "p10")[3].checks                      # 对照：查谓词的支确实在查
    assert seen > 5


def test_grip_is_the_command_sent():
    got, push = [], RuleBOnline.push
    ep = syn.episode(1)
    try:
        RuleBOnline.push = lambda self, b, t, g: got.append(float(g)) or push(self, b, t, g)
        log = run.PlainLog()
        scene = syn.FakeScene(ep)
        run.run_chain(scene, syn.fake_kit(ep["grip"]), ep["chain"], "b", 0, None, second=False, log=log)
    finally:
        RuleBOnline.push = push
    cmd = log.arrays({})["action_cmd"][:, -1]
    assert len(got) == len(cmd) > 10 and got == cmd.tolist() == scene.cmds


# ---------------------------------------------------------------- 在线与离线相同
def test_online_equals_offline():
    n, bad = syn.check(range(600))
    assert not bad, bad[:3]
    for a, c in n.items():
        assert min(c["never"], c["at_300"], c["after_300"], c["broke_then_reported"]) >= 10, (a, c)      # 几种情形都真的出现过


def test_comparison_can_fail():                                    # 数错一步，核对就会发现
    keep = dict(hd.HOLDS)
    try:
        for a in hd.ARMS:
            hd.HOLDS[a] = keep[a] + 1
            assert {x[1] for x in syn.check(range(60))[1]} == {a}
            hd.HOLDS[a] = keep[a]
    finally:
        hd.HOLDS.update(keep)


# ---------------------------------------------------------------- 两段的接线（假场景：末端严格按命令走）
class ChainScene:
    settle_steps, control_spec, state_spec = 10, LIBERO_OSC_ACTIONS, syn.SPEC

    def __init__(self, first, second, eef=(0.2, 0.1, 0.1)):
        """first(t) / second(t)：第 t 步之后两段的谓词；几何与 first 一致（谓词为真时碗在区域里）。"""
        self.first, self.second, self.eef0, self.cmds = first, second, np.array(eef, float), []

    def _state(self):
        obj, site = np.zeros((4, 3)), np.zeros((7, 3))
        obj[0] = [0.01, 0, 0.01] if self.first(self.t) else [0.5, 0, 0]
        return {"obj_pos": obj, "obj_quat": np.tile([0, 0, 0, 1.0], (4, 1)), "site_pos": site, "fixture_qpos": np.zeros(4), "eef_pos": self.p.copy(),
                "eef_quat": self.q.as_quat(), "gripper_qpos": np.array([0.04, -0.04])}

    def reset(self, init=None, seed=None, fixtures=None):
        self.t, self.p, self.q = 0, self.eef0.copy(), Rotation.from_rotvec([0, 0, 0.3])
        return self._state()

    def step(self, cmd):
        self.t += 1
        self.cmds.append(np.array(cmd, float))
        self.p, self.q = self.p + 0.05 * self.cmds[-1][:3], Rotation.from_rotvec(0.5 * self.cmds[-1][3:6]) * self.q
        return self._state()

    def check(self, goal):
        return bool((self.first if goal == syn.GOALS[S1] else self.second)(self.t))


class NoisePolicy:
    """动作只有夹爪（张开）；记下每次采样用的种子和抽到的数。"""

    def __init__(self):
        self.calls = []

    def predict_action(self, obs, generator=None):
        self.calls.append((generator.initial_seed(), torch.randn(4, generator=generator).tolist()))
        a = torch.zeros((1, 8, 7))
        a[..., -1] = -1
        return {"action": a}


def go(first, second, arm="p10", seed=31000, **kw):
    pol, scene, log = NoisePolicy(), ChainScene(first, second), run.PlainLog()
    regions = {S2: {"pos_mean": HOME.tolist(), "rms_radius": 0.01, "quat_mean_xyzw": [0, 0, 0, 1.0]}}
    kit = run.Kit(pol, Config(), lambda t: torch.zeros(512), None, syn.GOALS, regions, LIBERO_OSC_ACTIONS)
    out = run.run_chain(scene, kit, "S", arm, seed, None, log=log, **kw)
    return out, log.arrays({}), pol, scene


def repo_steps(out):
    return out["start_checks"][0]["steps"]


def test_second_stage_always_holds_10():
    """换段后 done_hold 必须是 10：不带过去第一段的 20 或 12，也不带过去已经数了几步。"""
    for arm, hold in hd.HOLDS.items():
        out, _, _, _ = go(lambda t: t >= 30, lambda t: True, arm)    # 第二段的谓词从头就是真：不清零就会早报
        assert out["holds"] == [hold, 10] and out["r"] == (30 + hold - 1 if arm != "b" else 32 + hold - 1), out["r"]      # 乙：第 32 步起五帧里有 3 帧
        assert out["r2"] == out["r"] + repo_steps(out) + 10 and out["finish"] == "plan_complete" and out["success"] and out["strict"]
        start = out["r"] + repo_steps(out)
        out, _, _, _ = go(lambda t: t >= 30, lambda t: start < t <= start + 9 or start + 20 < t <= start + 30, arm)
        assert out["r2"] == start + 30                              # 连续 9 步不够；断开后从头数满 10 步


def test_middle_resets_hold_between_episodes():                    # 同一个中间层接着跑下一回合，第一段又用回自己的步数
    class P:
        def predict_action(self, obs, generator=None):
            return {"action": torch.zeros((1, 8, 7))}
    mid = run.StageMiddle(P(), Config(), lambda t: torch.zeros(512), lambda t: False, first_hold=20)
    st = ChainScene(lambda t: False, lambda t: False).reset()
    for _ in range(2):
        mid.reset(st, 5)
        mid.set_instruction(S1)
        assert mid.done_hold == 20 and mid.gen.initial_seed() == 5
        mid.act()
        mid.done_count = 7
        assert mid.queue
        mid.set_instruction(S2)
        assert (mid.done_hold, mid.done_count, len(mid.queue), mid.gen.initial_seed()) == (10, 0, 0, 1_000_005)
        raises(RuntimeError, mid.set_instruction, S1)
    raises(RuntimeError, mid.set_instruction, S1, "retry")


def test_noise_streams():
    """第一段用回合种子；换段后重设，三支第二段抽到的数完全相同，与第一段多采样了几块无关。"""
    seen = {}
    for arm in hd.ARMS:
        out, _, pol, _ = go(lambda t: t >= 30, lambda t: False, arm)
        n1 = -(-out["r"] // 8)
        assert [s for s, _ in pol.calls] == [31000] * n1 + [1_031_000] * (len(pol.calls) - n1) and out["seeds"] == [31000, 1_031_000]
        g = torch.Generator().manual_seed(31000)
        assert [x for _, x in pol.calls[:n1]] == [torch.randn(4, generator=g).tolist() for _ in range(n1)]
        seen[arm] = (n1, [x for _, x in pol.calls[n1:]])
    assert seen["p10"][1] == seen["p20"][1] == seen["b"][1] and len(seen["b"][1]) == 38 and len({v[0] for v in seen.values()}) > 1
    _, _, pol, _ = go(lambda t: t >= 30, lambda t: False, "p10", seed2_offset=hd.SEED2_NOISE)
    assert pol.calls[-1][0] == 2_031_000 and pol.calls[5][1] != seen["p10"][1][0]


def test_step_300_is_done_not_timeout():
    out, _, _, _ = go(lambda t: t >= 291, lambda t: False)
    assert out["r"] == 300 and out["stage_end"] == 1 and out["finish"] == "timeout" and out["r2"] is None      # 第一段算完成；第二段走满 300 步
    assert out["steps"] == 300 + repo_steps(out) + 300 and out["success"] is False
    out, _, _, _ = go(lambda t: t >= 292, lambda t: False)
    assert out["r"] is None and out["steps"] == 300 and out["stage_end"] == 0 and out["finish"] == "timeout"
    out, _, _, _ = go(lambda t: t >= 30, lambda t: False)
    last = out["r"] + repo_steps(out) + 300
    out, _, _, _ = go(lambda t: t >= 30, lambda t: t > last - 10)
    assert out["r2"] == last == out["steps"] and out["strict"]
    out, _, _, _ = go(lambda t: t >= 30, lambda t: t > last - 5)      # 到第 300 步才刚打开：主口径成功，严格口径不算
    assert out["r2"] is None and out["finish"] == "timeout" and out["success"] and out["strict"] is False


def test_recorded_before_the_action():                             # 哪一段、谁在动、哪一相：都是发出动作之前的状态；移位步的 action_policy 缺失
    for eef, first in (((0.2, 0.1, 0.1), "lift"), ((0.2, 0.1, 0.4), "move_xy")):
        ChainScene.__init__.__defaults__ = (eef,)
        out, z, _, scene = go(lambda t: t >= 30, lambda t: False, "p20")
        r, n = out["r"], repo_steps(out)
        assert z["segment"].tolist() == [0] * r + [1] * (len(z["segment"]) - r)
        assert z["actor"].tolist() == [0] * r + [1] * n + [0] * 300 and hd.PHASES[z["phase"][r]] == first
        assert [int(np.sum(z["phase"] == i)) for i in range(4)] == [out["start_checks"][0]["phase_steps"][p] for p in hd.PHASES]
        assert np.array_equal(np.isnan(z["action_policy"]).all(1), z["actor"] == 1) and np.isfinite(z["action_policy"][z["actor"] == 0]).all()
        assert z["action_policy"].dtype == np.float32 and (z["action_cmd"][r:r + n, -1] == -1).all() and np.array_equal(z["action_cmd"], np.array(scene.cmds))
        assert len(z["state_eef_pos"]) == len(z["action_cmd"]) + 1
    ChainScene.__init__.__defaults__ = ((0.2, 0.1, 0.1),)


# ---------------------------------------------------------------- 逐位比较与每个回合的数
BODIES = {"gripper0_leftfinger": "finger_l", "gripper0_rightfinger": "finger_r", "gripper0_right_gripper": "palm", "flat_stove_1_burner": "flat_stove_1", "table": "table"}


def record(r=20, repo=6, T=60, touch=(), bowl=None, bodies=tuple(BODIES), pred=None, arm="p10", first_phase="lift", r2=None):
    """手工造的整链记录：touch = [(步, 子步, 刚体)]；碗默认一直在炉子上不动。"""
    pos = np.tile([0.01, 0, 0.02], (T + 1, 1)) if bowl is None else np.array(bowl, float)
    mask = np.zeros((T, len(bodies)), np.uint32)
    for s, sub, b in touch:
        mask[s - 1, bodies.index(b)] |= np.uint32(1 << sub)
    site = syn.GOALS[S1][0][2]
    act = np.zeros(T, np.int8)
    if r is not None:
        act[r:r + repo] = 1
    ph = np.where(act == 1, hd.PHASES.index(first_phase), -1).astype(np.int8)
    q = np.full((T + 1, 2), 0.03)
    q[:, 1] *= -1
    return {"contact_mask": mask, "contact_bodies": np.array(bodies), "contact_class": np.array([BODIES[b] for b in bodies]), "state_obj_pos": pos[:, None],
            "state_site_pos": np.zeros((T + 1, 1, 3)), "state_gripper_qpos": q, "action_cmd": -np.ones((T, 7)), "pred": np.ones(T, bool) if pred is None else pred,
            "actor": act, "phase": ph,
            "meta": {"object": "bowl", "site": site, "state_objects": ["bowl"], "state_sites": [site], "r": r, "r2": r2, "steps": T, "chain": "S", "arm": arm,
                     "episode": 3, "start": 3, "seed": 31003, "finish": "plan_complete", "success": True, "strict": True, "end_pred": [True, True], "seconds": 1.0,
                     "start_checks": [{"dist": 0.2, "dist_after": 0.01, "repositioned": repo > 0, "steps": repo,
                                       "phase_steps": {p: repo * (p == first_phase) for p in hd.PHASES}}]}}


def test_contact_at_handoff():
    L, R, P = list(BODIES)[:3]
    kind = lambda *t: hs.mechanism(record(touch=t))["contact0"]
    assert kind() == "无" and kind((21, 0, P)) == "只有手掌" and kind((21, 0, L)) == kind((21, 0, R), (21, 0, P)) == "有手指、不是两指同时"
    assert kind((21, 0, L), (21, 0, R)) == "两指同时"
    assert kind((21, 1, L), (20, 24, L), (21, 0, "table")) == "无"     # 只看第 r+1 步第 0 子步，只看手
    m = hs.mechanism(record(touch=[(20, 13, P)]))
    assert m["touch_r"] and not hs.mechanism(record(touch=[(21, 0, P)]))["touch_r"]
    assert m["grip_open_r"] and abs(m["width_r"] - 0.06) < 1e-12 and m["first_phase"] == "lift" and m["repo_steps"] == 6
    assert hs.mechanism(record(r=60, repo=0, T=60))["contact0"] is None                              # 没有下一步：缺失


def test_bowl_after_handoff():
    L, T = "gripper0_leftfinger", 60
    pos = np.tile([0.01, 0, 0.02], (T + 1, 1))
    pos[25, 2] += 0.05                                              # 第 25 步最高，但手没碰
    pos[27, 2] += 0.012                                             # 第 27 步手碰着
    pos[41, 2] += 0.09                                              # r + 21：超出 20 步
    pos[50, :2] += [0.03, 0.04]                                     # 水平挪了 5 厘米又回来
    m = hs.mechanism(record(touch=[(27, 4, L), (30, 0, L), (41, 0, L)], bowl=pos))
    assert abs(m["lift"] - 0.012) < 1e-12 and abs(m["slide"] - 0.05) < 1e-12
    assert hs.mechanism(record(bowl=pos))["lift"] is None           # 一步都没碰过
    pos[-1] = [0.5, 0, 0.02]
    pred = np.ones(T, bool)
    pred[-1] = False
    m = hs.mechanism(record(bowl=pos, pred=pred, touch=[(60, 24, "flat_stove_1_burner")]))
    assert m["end"] == {"pred": False, "inside": False, "support": True}
    assert hs.mechanism(record(r=None))["contact0"] is None and hs.mechanism(record(r=None))["end"]["pred"] is True


def test_prefix_compare():
    keys = {k: np.zeros((60, 2)) for k in hs.STEP_KEYS} | {k: np.zeros((61, 2)) for k in hs.STATE_KEYS} | {k: np.zeros(3) for k in hs.WHOLE_KEYS}
    L = "gripper0_leftfinger"
    a = {**keys, **{k: v for k, v in record(touch=[(5, 0, L), (50, 0, "table")]).items() if k.startswith("contact")}}
    b = {**keys, **{k: v for k, v in record(touch=[(5, 0, L)], bodies=("table", L)).items() if k.startswith("contact")}}
    assert hs.prefix_diff(a, b, 49) == [] and hs.prefix_diff(a, b, 50) == ["contact"]      # 刚体表的顺序、多少不同没关系，按名字比
    c = {k: v.copy() for k, v in a.items()}
    c["action_cmd"][20, 0] = 1e-300                                 # 第 21 步的命令
    c["state_eef_pos"][31, 1] = -0.0                                # s_31：−0.0 也算不同
    assert hs.prefix_diff(a, c, 20) == [] and hs.prefix_diff(a, c, 21) == ["action_cmd"] and hs.prefix_diff(a, c, 31) == ["action_cmd", "state_eef_pos"]
    assert hs.prefix_diff(a, c, 61) == ["长度不够"]


# ---------------------------------------------------------------- 统计
def test_paired_by_hand():
    start = np.tile(np.arange(50), 4)
    x, y = np.zeros(200, int), np.zeros(200, int)
    p = hs.paired(x, y, start)
    assert p["ci"] is None and p["p_flip"] is None and hs.paired_text(p) == "200 回合里没有不同"
    x[[0, 50, 100, 150]] = 1                                        # 起点 0 的 4 个回合全赢：整簇一起，只相当于一次
    p = hs.paired(x, y, start)
    assert (p["win"], p["lose"], p["diff"]) == (4, 0, 0.02) and p["p_mcnemar"] == 0.125 and p["p_flip"] == 1.0
    boot = np.random.default_rng(20261226).integers(0, 50, (10_000, 50))
    assert p["ci"] == [float(v) for v in np.quantile((boot == 0).sum(1) * 4 / 200, [0.025, 0.975])] and p["ci"][0] == 0      # 整簇重抽，手算
    x = np.isin(start, range(12)).astype(int) * (np.arange(200) < 50)      # 12 个起点各赢 1 个
    y = np.isin(start, range(40, 43)).astype(int) * (np.arange(200) < 50)  # 3 个起点各输 1 个
    p = hs.paired(x, y, start)
    assert abs(p["p_flip"] - signflip_exact([1] * 12 + [-1] * 3)) < 0.01 and abs(p["p_mcnemar"] - 0.0352) < 1e-3
    lo, hi = p["ci"]
    assert 0 < lo < 0.045 < hi and abs((hi - lo) / 2 - 1.96 * np.sqrt((15 - 81 / 50) / 200 ** 2)) < 0.006
    assert "区间全在 0 以上" in hs.reading(p) and "不能写成一样好" in hs.reading(dict(p, ci=[-0.01, 0.02])) and "变差" in hs.reading(dict(p, ci=[-0.05, -0.01]))


def rows(n=200, change=lambda c, a, ep: {}):
    """正式批的合成行：默认全部成功、没有接触。"""
    out = []
    for c in hd.CHAINS:
        for a in hd.ARMS:
            for ep in range(n):
                m = {**hs.mechanism(record(r=20 + {"p10": 0, "p20": 10, "b": 5}[a])), "chain": c, "arm": a, "episode": ep, "start": ep % 50, "seed": 51000 + ep,
                     "r": 100 + {"p10": 0, "p20": 10, "b": 5}[a], "r2": 200, "steps": 200, "finish": "plan_complete", "success": True, "strict": True,
                     "end_pred": [True, True], "where": "两段都报了", "seconds": 1.0}
                out.append({**m, **change(c, a, ep)})
    return out


def test_formal_report_and_predictions():
    fail = {"success": False, "strict": False, "end": {"pred": False, "inside": True, "support": False}, "end_pred": [False, True]}

    def change(c, a, ep):
        d = {}
        if a == "p10" and ep < 20:
            d.update(contact0=hs.HAND[1 + ep % 3], lift=0.02 if ep < 5 else 0.001)
        if a == "p10" and ep < 6:
            d.update(fail)
        if c == "D" and a == "b" and ep < 30:
            d.update(first_phase="move_xy")
        if c == "D" and a == "b" and ep == 7:
            d.update(r=None, r2=None, contact0=None, first_phase=None, lift=None, slide=None, where="第一段", finish="timeout", steps=300, **fail)
        if c == "S" and a == "b" and ep == 9:
            d.update(pred_r=False, strict=False, r2=None, where="第二段", finish="timeout")
        return d
    R = rows(change=change)
    out, comp = hs.formal_report(R, [r for r in rows(50) if r["arm"] == "p10"])
    text = "\n".join(out)
    by = {(p["chain"], p["a"], p["b"], p["metric"]): p for p in comp}
    assert len(comp) == 12
    assert (by["S", "b", "p10", "success"]["win"], by["S", "b", "p10", "success"]["lose"]) == (6, 0) and by["S", "b", "p10", "success"]["diff"] == 0.03
    assert (by["S", "b", "p10", "strict"]["win"], by["S", "b", "p10", "strict"]["lose"]) == (6, 1)         # 两个口径分开算
    assert (by["D", "b", "p20", "success"]["win"], by["D", "b", "p20", "success"]["lose"]) == (0, 1) and by["S", "p20", "p10", "success"]["win"] == 6
    assert "200 回合里没有不同" in text                             # S：乙 − 二十步，主口径
    assert "**两种口径不一致的回合**：1 个：S 乙 回合 9（种子 51009，起点 9）" in text
    assert "**乙没报的回合**：1 个；D 乙 回合 7" in text and "**乙报时谓词为假的回合**：1 个；S 乙 回合 9" in text
    row = lambda head: next(line for line in text.split(head)[1].splitlines() if line.startswith("| S · 十步"))
    assert row("### 交接瞬间").split(" | ")[1:6] == ["200", "180", "7", "7", "6"]
    assert row("### 换指令之后").split(" | ")[2:5] == ["20", "0.10（0.10～2.00）", "5"]
    assert "| S | 50 | 0 | 6 | 12.0% |" in text                     # 噪声诊断：正式批失败的 6 个换噪声后都成功
    P = {(w, c): ok for w, c, _, _, ok in hs.predictions(R)}
    assert P["Claude 2", "S"] and P["Claude 3", "S"] and P["Claude 4", "D"] and P["Astra 1", "S"] and P["Astra 2", "D"] and P["Astra 2", "S"] and P["Astra 3", "D"]
    none = hs.predictions(rows(change=lambda c, a, ep: {"r": None, "contact0": None, "first_phase": None, "lift": None}))
    assert {w for w, _, _, _, ok in none if ok is None} == {"Astra 1", "Astra 2", "Astra 3"}      # 分母为零：不可判
    raises(ValueError, hs.comparisons, R[1:])                       # 少一个回合就不给配对


def test_gate():
    base = lambda h, s: [{"chain": c, "r": 1 if i < h else None, "r2": 2 if i < s else None} for c in "SD" for i in range(20)]
    G = lambda h, s: hs.gate(base(h, s), hd.GATE_HANDOFF, hd.GATE_SECOND)["S"]["passed"]
    assert G(15, 12) and not G(15, 11) and not G(14, 14) and G(20, 16) and not G(20, 15) and not G(0, 0)


def test_rule_constants_not_copied():                              # 在线写法不重写数字：区域常量改了，它也跟着变
    site, z = syn.GOALS[S1][0][2], np.zeros(3)
    keep = cr.REGION[site]
    try:
        cr.REGION[site] = ((1, 1, 1), (2, 2, 2))
        assert not RuleBOnline(site, z, z).frames[0] and RuleBOnline(site, z + 1.5, z).frames[0]
    finally:
        cr.REGION[site] = keep


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("通过", name)
