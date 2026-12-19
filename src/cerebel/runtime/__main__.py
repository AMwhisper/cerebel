"""python -m cerebel.runtime：自检（假环境 + 假策略，不需要 LIBERO 和 checkpoint），检查事件、交接与上层逻辑。"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from cerebel.control import ControlAdapter
from cerebel.protocols import ControlSpec
from cerebel.runtime import Cerebel, Repositioner, StallDetector, run_episode
from cerebel.upper import ScriptedPlanner   # 自检用写死的上层驱动循环（runtime 包本身不依赖 upper）

SPEC = ControlSpec(kind="eef_delta", dim=7, pos_scale=0.05, rot_scale=0.5)   # 假环境：与 LIBERO 的 OSC 相同的尺度
ADAPT = ControlAdapter(SPEC, SPEC)                  # 策略动作原样透传；移位的末端增量按 5 厘米 / 0.5 弧度换算


def run(*args, **kw):                               # 自检里的回合都经过同一个控制适配层
    return run_episode(*args, adapter=ADAPT, **kw)


# 自检：用一个假的"环境 + 策略"检查事件、交接与上层逻辑，不需要 LIBERO 和 checkpoint。
from cerebel.config import Config

cfg = Config()

class FakePolicy:                                   # 动作 = 常数；记录被调用了几次（= 采样了几个动作块）
    def __init__(self):
        self.calls = 0

    def predict_action(self, obs, generator=None):
        self.calls += 1
        return {"action": torch.zeros((1, cfg.n_action_steps, 7))}

def state(x, obj=0.0, joint=0.0):                   # 末端在 (x, 0, 0)
    return {"obj_pos": np.full((4, 3), obj), "obj_quat": np.tile([0, 0, 0, 1.0], (4, 1)),
            "site_pos": np.zeros((7, 3)), "fixture_qpos": np.full(4, joint),
            "eef_pos": np.array([x, 0, 0.0]), "eef_quat": np.array([0, 0, 0, 1.0]), "gripper_qpos": np.zeros(2)}

enc = {t: torch.full((512,), float(i)) for i, t in enumerate("abc")}
summary = lambda out: [(e["kind"], e["instruction"], e["step"], e["instr_step"], e["retries"]) for e in out["events"]]

# 1. 停滞检测：不满 W 步不触发；末端、物体、关节任何一项有明显变化都不触发
det = StallDetector(window=5, dist=0.01)
det.reset(state(0))
assert [det.push(state(0)) for _ in range(5)] == [False] * 4 + [True]
for kw in ({}, {"obj": 1}, {"joint": 1}):                                  # 末端 / 物体 / 抽屉 7 步动了 2.1 厘米
    det.reset(state(0))
    assert not any(det.push(state(0.003 * i * (not kw), **{k: 0.003 * i for k in kw})) for i in range(1, 8))

# 2. 两段指令的链（retry 模式）：a 在第 11 步完成（丢弃剩下的动作、换指令）；b 原地不动 → stalled → 重新下达 → 再 stalled → 失败
x = {"n": 0}                                        # 末端走过的步数（整数，避免浮点累加误差），每步 1 毫米
done_at = {"a": lambda: x["n"] >= 11, "b": lambda: False}
pol = FakePolicy()
mid = Cerebel(pol, cfg, encode=enc.__getitem__, is_done=lambda t: done_at[t](), stall=StallDetector(window=20, dist=0.01))

def env_step(a):                                    # "a" 阶段每步前进 1 毫米，"b" 阶段不动
    x["n"] += mid.instruction == "a"
    return state(0.001 * x["n"])

out = run(ScriptedPlanner({"task": ["a", "b"]}, on_stall="retry"), mid, "task", state(0), 0, env_step)
assert summary(out) == [("done", "a", 11, 11, 0), ("stalled", "b", 31, 20, 0), ("stalled", "b", 51, 40, 1)], summary(out)
assert out["finish"] == "stalled"
assert pol.calls == 2 + 3 + 3, pol.calls            # a：2 块（丢弃第 2 块剩下的 5 步）；b：20 步 3 块，重新下达后再 3 块
assert len(mid.hist.frames) == cfg.n_obs_steps

# 3. report 模式：stalled 只报告、不打断（不重新采样），每 W 步报告一次，直到 timeout
x["n"], pol = 0, FakePolicy()
mid = Cerebel(pol, cfg, encode=enc.__getitem__, is_done=lambda t: done_at[t](), max_instr_steps=50,
              stall=StallDetector(window=20, dist=0.01))
out = run(ScriptedPlanner({"task": ["a", "b"]}), mid, "task", state(0), 0, env_step)
assert summary(out) == [("done", "a", 11, 11, 0), ("stalled", "b", 31, 20, 0), ("stalled", "b", 51, 40, 0),
                        ("timeout", "b", 61, 50, 0)], summary(out)
assert pol.calls == 2 + 7, pol.calls                # b：50 步连续执行 = 7 块，stalled 没有清空队列
assert out["finish"] == "timeout" and [c["kind"] for c in out["commands"]] == ["instruct", "instruct", "finish"]

# 4. 前置条件：b 需要"门开着"。a 让门打开；b 执行到第 7 步门被关上 → 下一次 tick 插入 a → 完成后回到 b（步数接着算）
w = {"door": False, "a": 0, "b": 0, "close_at": {7}}

def env_step2(act):
    if mid.instruction == "a":
        w["a"] += 1
        w["door"] = w["door"] or w["a"] % 5 == 0    # a 每执行 5 步把门打开
    else:
        w["b"] += 1
        if w["b"] in w["close_at"]:
            w["door"] = False
    return state(0.001 * (w["a"] + w["b"]))         # 末端一直在动，不会 stalled

DOOR = [["open", "door"]]
is_done = {"a": lambda: w["door"], "b": lambda: w["b"] >= 30}
mk_mid = lambda: Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: is_done[t](),
                         stall=StallDetector(window=20, dist=0.01))
mk_planner = lambda: ScriptedPlanner({"task": [("a", None), ("b", DOOR)]}, check=lambda p: w["door"],
                                     restore=[(DOOR, "a")], max_inserts=2)
mid, planner = mk_mid(), mk_planner()
out = run(planner, mid, "task", state(0), 0, env_step2, tick_every=4)
# 第 5 步 a 完成 → b；第 12 步（b 的第 7 步）门被关，第 12 步正好是 tick → 插入 a；第 17 步 a 完成 → 回到 b（第 7 步）；b 再走 23 步
assert summary(out) == [("done", "a", 5, 5, 0), ("done", "a", 17, 5, 0), ("done", "b", 40, 30, 0)], summary(out)
assert [(c["step"], c["kind"], c["instruction"], c["mode"]) for c in out["commands"]] == [
    (0, "instruct", "a", "new"), (5, "instruct", "b", "new"), (12, "instruct", "a", "new"),
    (17, "instruct", "b", "resume"), (40, "finish", None, "new")], out["commands"]
assert out["finish"] == "plan_complete" and planner.inserts == 1

# 5. 最多插入 2 次：门在 b 的第 7、14、21 步各被关一次 → 前两次插入 a，第三次只记录；之后门一直关着，b 照常执行到完成
w.update(door=False, a=0, b=0, close_at={7, 14, 21})
mid, planner = mk_mid(), mk_planner()
out = run(planner, mid, "task", state(0), 0, env_step2, tick_every=4)
pf = [t for t in planner.trace if t["what"] == "precondition_false"]
assert planner.inserts == 2 and [t["inserted"] for t in pf[:2]] == ["a", "a"] and all(t["inserted"] is None for t in pf[2:])
assert out["finish"] == "plan_complete" and out["events"][-1]["instr_step"] == 30

# 6. 超时：一直在动、永远不完成 → 第 max_instr_steps 步 timeout
x["n"] = 0
mid = Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: False, max_instr_steps=30,
              stall=StallDetector(window=20, dist=0.01))

def moving(a):
    x["n"] += 1
    return state(0.001 * x["n"])

out = run(ScriptedPlanner({"task": ["a"]}), mid, "task", state(0), 0, moving)
assert [(e["kind"], e["step"]) for e in out["events"]] == [("timeout", 30)] and out["finish"] == "timeout"
# 6b. on_timeout="reissue"：第一次 timeout 后以 new 模式重新下达同一条（步数从 0 计），第二次 timeout 才结束；
#     a 完成后计数清零，b 也能重下一次
x["n"] = 0
mid = Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: False, max_instr_steps=30,
              stall=StallDetector(window=20, dist=0.01))
out = run(ScriptedPlanner({"task": ["a"]}, on_timeout="reissue"), mid, "task", state(0), 0, moving)
assert [(e["kind"], e["step"], e["instr_step"]) for e in out["events"]] == [("timeout", 30, 30), ("timeout", 60, 30)]
assert [(c["step"], c["kind"], c["mode"], c["reason"]) for c in out["commands"]] == [
    (0, "instruct", "new", ""), (30, "instruct", "new", "reissue"), (60, "finish", "new", "timeout")], out["commands"]
x["n"] = 0
done_a = {"a": lambda: x["n"] >= 40, "b": lambda: False}          # a 第一次超时（第 30 步），重下后第 40 步完成
mid = Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: done_a[t](), max_instr_steps=30,
              stall=StallDetector(window=20, dist=0.01))
out = run(ScriptedPlanner({"task": ["a", "b"]}, on_timeout="reissue"), mid, "task", state(0), 0, moving)
assert [(e["kind"], e["instruction"], e["step"]) for e in out["events"]] == [
    ("timeout", "a", 30), ("done", "a", 40), ("timeout", "b", 70), ("timeout", "b", 100)], out["events"]
assert out["finish"] == "timeout"
# 7. 起始区域与移位：理想的假环境（末端严格按动作移动）。a 结束时末端在远处 → 切换到 b 前先移位：
#    抬升 → 水平移动 → 调整朝向（不需要下降），报告 reposition，之后 b 的步数从 0 计；回合的第一条指令不检查
kin = {"p": np.array([0.0, 0.0, 1.0]), "q": Rotation.identity()}
regions = {"a": {"pos_mean": [0, 0, 1.0], "rms_radius": 0.01, "quat_mean_xyzw": [0, 0, 0, 1.0]},
           "b": {"pos_mean": [-0.2, 0.1, 1.2], "rms_radius": 0.01,
                 "quat_mean_xyzw": Rotation.from_euler("z", 30, degrees=True).as_quat().tolist()}}

def kstate():
    st = state(0)
    st["eef_pos"], st["eef_quat"] = kin["p"].copy(), kin["q"].as_quat()
    return st

def kin_step(act):
    if mid.repositioning:
        kin["p"] = kin["p"] + np.asarray(act[:3]) * 0.05
        kin["q"] = Rotation.from_rotvec(np.asarray(act[3:6]) * 0.5) * kin["q"]
    else:                                           # 策略执行 a：每步沿 x 走 2 厘米、z 降 1 厘米
        kin["p"] = kin["p"] + (np.array([0.02, 0, -0.01]) if mid.instruction == "a" else 0)
    return kstate()

is_done2 = {"a": lambda: kin["p"][0] >= 0.2 - 1e-9, "b": lambda: mid.instr_step >= 5}
mid = Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: is_done2[t](), start_regions=regions,
              repositioner=Repositioner(), stall=StallDetector(window=1000))
out = run(ScriptedPlanner({"task": ["a", "b"]}), mid, "task", kstate(), 0, kin_step)
kinds = [(e["kind"], e["instruction"], e["instr_step"]) for e in out["events"]]
assert kinds == [("done", "a", 10), ("reposition", "b", 0), ("done", "b", 5)], kinds
rp_ev = out["events"][1]["info"]
assert len(mid.start_checks) == 1 and rp_ev["outside"] and rp_ev["dist_after"] < 0.005 and rp_ev["ang_after_deg"] < 2
assert rp_ev["phase_steps"]["lift"] > 0 and rp_ev["phase_steps"]["lower"] == 0 and rp_ev["phase_steps"]["rotate"] > 0
assert out["events"][2]["step"] == out["events"][1]["step"] + 5           # 移位的步数不计入 b 的步数
# 已经在区域内：不移位，只记录距离
kin.update(p=np.array([-0.2, 0.1, 1.2]), q=Rotation.from_quat(regions["b"]["quat_mean_xyzw"]))
is_done2["a"] = lambda: True
mid = Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: is_done2[t](), start_regions=regions,
              repositioner=Repositioner(), stall=StallDetector(window=1000))
out = run(ScriptedPlanner({"task": ["a", "b"]}), mid, "task", kstate(), 0, kin_step)
assert [e["kind"] for e in out["events"]] == ["done", "done"] and not mid.start_checks[0]["outside"]

# 8. done 消抖：a 的完成谓词在第 11 步成立、第 12 步变假（物体晃了一下）、第 13 步起一直成立。
#    done_hold=1：第 11 步就报告（与之前相同）；done_hold=3：第 12 步清零，第 13、14、15 步连续成立 → 第 15 步报告
flicker = lambda n: n >= 11 and n != 12
for hold, expect in ((1, 11), (3, 15)):
    x["n"] = 0
    mid = Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: flicker(x["n"]), done_hold=hold,
                  stall=StallDetector(window=1000))
    out = run(ScriptedPlanner({"task": ["a"]}), mid, "task", state(0), 0, moving)
    assert [(e["kind"], e["step"]) for e in out["events"]] == [("done", expect)], (hold, out["events"])

# 9. 观测变换只改变策略看到的观测：b 执行时把旋钮（fixture 第 4 维）置 0；完成判断用的仍是真实状态
class SpyPolicy(FakePolicy):                        # 记录每次采样时策略看到的旋钮值（两帧历史）
    def __init__(self):
        super().__init__()
        self.knob = []

    def predict_action(self, obs, generator=None):
        self.knob.append(obs["fixture"][0, :, 3].tolist())
        return super().predict_action(obs, generator)

def zero_knob(st, instruction):
    if instruction != "b":
        return st
    st = dict(st)                                   # 新字典 + 新数组，不改真实状态
    st["fixture_qpos"] = st["fixture_qpos"].copy()
    st["fixture_qpos"][3] = 0.0
    return st

seen_true = []
spy = SpyPolicy()
x["n"] = 0
mid = Cerebel(spy, cfg, encode=enc.__getitem__, stall=StallDetector(window=1000), obs_transform=zero_knob,
              is_done=lambda t: (seen_true.append(float(mid.state["fixture_qpos"][3])) or True) and x["n"] >= 10)
out = run(ScriptedPlanner({"task": ["a", "b"]}), mid, "task", state(0, joint=0.8), 0,
                  lambda a: (x.__setitem__("n", x["n"] + 1), state(0.001 * x["n"], joint=0.8))[1])
# a 在第 10 步完成：a 采样了 2 块（第 0、8 步），切换到 b 后采样 1 块，b 随即完成
assert len(spy.knob) == 3, spy.knob
assert np.allclose(spy.knob[:2], 0.8), spy.knob             # a：不变换
assert np.allclose(spy.knob[2], 0.0), spy.knob              # b：历史里两帧都被置 0（包括 a 时期留下的那帧）
assert all(v == 0.8 for v in seen_true)                       # 完成判断看到的是真实的旋钮值
mid_plain = Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: False)
mid_plain.reset(state(0, joint=0.8), 0)
mid_plain.set_instruction("a")
ref = mid_plain.hist.obs(mid_plain.instr_vec, None, cfg)
got = mid_plain.policy_obs()
assert all(torch.equal(ref[k], got[k]) for k in ref)          # 没有变换时与 ObsHistory.obs 逐位相同
# 10. check_first：回合的第一条指令在起始区域外。默认不检查（直接执行）；check_first=True 时先移位、报告 reposition，
#     之后与"切换时移位"完全一样（步数从 0 计）。status() 返回副本：之后的变化不影响已经拿到的快照
def first_outside(check_first):
    global mid                                          # kin_step 读的是模块级的 mid
    kin.update(p=np.array([0.0, 0.0, 1.0]), q=Rotation.identity())
    mid = Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: mid.instr_step >= 5, start_regions=regions,
                  repositioner=Repositioner(), stall=StallDetector(window=1000), check_first=check_first)
    snaps = []
    out = run(ScriptedPlanner({"task": ["b"]}), mid, "task", kstate(), 0, kin_step,
                      on_step=lambda ev, cmds: snaps.append(mid.status()))
    return mid, out, snaps


mid, out, snaps = first_outside(False)
assert [(e["kind"], e["instr_step"]) for e in out["events"]] == [("done", 5)] and mid.start_checks == []
mid, out, snaps = first_outside(True)
assert [(e["kind"], e["instruction"], e["instr_step"]) for e in out["events"]] == [("reposition", "b", 0), ("done", "b", 5)]
assert len(mid.start_checks) == 1 and mid.start_checks[0]["repositioned"] and out["events"][0]["info"]["dist_after"] < 0.005
assert snaps[0].repositioning and snaps[0].reposition_phase == "lift" and snaps[0].start_checks[0]["repositioned"] is False
assert not snaps[-1].repositioning and snaps[-1].reposition_phase is None and snaps[-1].instr_step == 5
assert snaps[-1].step == out["steps"] and snaps[-1].instruction == "b" and snaps[-1].retries == 0

print("runtime 自检通过：停滞检测；done 交接（丢弃动作块、保留历史）；stalled 的 retry / report 两种处理；"
      "前置条件监控（插入、回到原指令、步数接着算、最多插入 2 次）；timeout（含超时后重下一次）；起始区域检查与移位（含回合第一条指令的 check_first）；"
      "done 消抖；观测变换只作用于策略输入；status() 快照")
