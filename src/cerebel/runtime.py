"""Cerebel 运行时：上层与中间层之间的事件接口，以及把两者和环境连起来跑一个回合的循环。

    上层 Planner                       中间层 Cerebel                         环境
    start(task) ── Command ──▶ set_instruction(text)
                               act() ──────────── 动作 ───────────────▶ step(action)
                               observe(state) ◀── 数值状态（快感知 + 本体）──┘
    on_event(Event) ◀── 事件 ── done / stalled / timeout（每一步检查；没有事件时不打扰上层）
         └── Command：下达下一条指令 / 重新下达同一条（retry）/ 结束（finish）

接口按"将来接大模型"设计：
  - 上层只看到事件（Event），回复命令（Command），不接触动作和数值状态。
    将来换成大模型时，事件就是它收到的消息（约 1 Hz 的慢环），Command 就是它的回复；现在用 ScriptedPlanner 写死。
  - 中间层只对当前原子指令负责：执行它，并报告完成 / 停滞 / 超时。整个任务是否完成由上层决定。
  - 完成判断由外部注入（is_done）：v0 用 LIBERO 的 BDDL 谓词（仿真真值），将来可换成视觉判断。
  - 指令文本 → 向量由外部注入（encode）：v0 查 checkpoint 里的 CLIP 向量表，将来可直接用 CLIP 编码任意措辞。

交接规则：
  - done：丢弃动作队列里剩下的动作，切换到下一条指令；观测历史保留（不重新用第一帧填充）。
  - stalled：上层重新下达同一条指令（清空动作队列、重新采样），最多 max_retries 次；再次 stalled 就判失败。
  - timeout：单条指令执行满 max_instr_steps 步（重新下达不重置这个计数），判失败。
同一步里同时满足时，done 优先于 timeout，timeout 优先于 stalled。
"""
import collections
from dataclasses import asdict, dataclass

import numpy as np
import torch

from cerebel.data.libero_goal import ObsHistory

# 停滞检测的默认参数，由 scripts/calibrate_stall.py 在 550 段示教上校准（示教都是成功的，任何触发都是误报）：
# W ∈ {20, 40, 60}、D ∈ {0.5, 1, 2} 厘米中，W = 20 在三个 D 下都有误报（1 / 2 / 21 段），W = 40、60 全部为 0；
# 取误报为 0 且最灵敏的（W 最小，再取 D 最大）。W = 40 时零误报的 D 最大可到 3.74 厘米，2 厘米留有余量。
STALL_WINDOW = 40          # W：最近 W 步（20 Hz 下 2 秒）
STALL_DIST = 0.02          # D：末端在 W 步内的移动范围（米）
STALL_OBJ_TOL = 0.01       # 物体位置"没有明显变化"：每个物体 W 步内的移动范围 < 1 厘米
STALL_JOINT_TOL = 0.01     # 设施关节"没有明显变化"：每个关节 W 步内 max − min < 0.01（抽屉为米，旋钮为弧度）
MAX_INSTR_STEPS = 300      # 单条指令的步数上限（与 eval_libero.py 的回合上限相同）


@dataclass
class Event:
    """中间层 → 上层。"""
    kind: str              # "done"：完成谓词成立；"stalled"：停滞；"timeout"：超过步数上限
    instruction: str       # 当前指令
    step: int              # 回合总步数（事件发生在第几步之后）
    instr_step: int        # 这条指令已执行的步数（含重新下达之后的步数）
    retries: int           # 这条指令已经重新下达过几次


@dataclass
class Command:
    """上层 → 中间层。"""
    kind: str              # "instruct"：执行 instruction；"finish"：结束回合
    instruction: str = None
    retry: bool = False    # 重新下达同一条指令（清空动作队列、重新采样，不重置这条指令的步数计数）
    reason: str = ""       # finish 的原因：plan_complete / stalled / timeout / max_total_steps


def motion_range(x):
    """窗口内的移动范围：[W+1, ..., 3] 位置 → 包围盒对角线长度 ‖max − min‖（对最后一维求范数）。"""
    return np.linalg.norm(x.max(axis=0) - x.min(axis=0), axis=-1)


class StallDetector:
    """停滞检测：最近 W 步内（W+1 个状态）同时满足
        末端移动范围 < D，
        每个物体的移动范围 < obj_tol，
        每个设施关节 max − min < joint_tol。
    移动范围 = 位置包围盒的对角线长度。所有物体、所有关节用同一个规则，不区分是哪个物体。
    指令开始（或重新下达）时 reset，之后满 W 步才可能触发。
    """

    def __init__(self, window=STALL_WINDOW, dist=STALL_DIST, obj_tol=STALL_OBJ_TOL, joint_tol=STALL_JOINT_TOL):
        self.window, self.dist, self.obj_tol, self.joint_tol = window, dist, obj_tol, joint_tol
        self.buf = collections.deque(maxlen=window + 1)

    def reset(self, state):
        self.buf.clear()
        self.buf.append(state)

    def push(self, state):
        """加入新状态，返回是否停滞。"""
        self.buf.append(state)
        if len(self.buf) <= self.window:                    # 不满 W 步
            return False
        r = self.ranges()
        return r["eef"] < self.dist and r["obj"] < self.obj_tol and r["joint"] < self.joint_tol

    def ranges(self):
        """窗口内的移动范围：末端、物体（最大的那个）、设施关节（最大的那个）。"""
        st = lambda k: np.stack([s[k] for s in self.buf])
        return {"eef": float(motion_range(st("eef_pos"))),
                "obj": float(motion_range(st("obj_pos")).max()),
                "joint": float(np.ptp(st("fixture_qpos"), axis=0).max())}


class Cerebel:
    """中间层：原子指令 + 数值状态 → 动作；每一步向上层报告事件（或 None）。

    policy   TransformerDiffusionPolicy（已载入权重、eval 模式）
    encode   指令文本 → 指令向量（CLIP，512 维）
    is_done  指令文本 → 当前状态下这条指令是否完成
    """

    def __init__(self, policy, cfg, encode, is_done, name_emb=None, stall=None,
                 max_instr_steps=MAX_INSTR_STEPS, device="cpu"):
        self.policy, self.cfg, self.encode, self.is_done = policy, cfg, encode, is_done
        self.name_emb, self.device = name_emb, torch.device(device)
        self.stall = stall or StallDetector()
        self.max_instr_steps = max_instr_steps

    def reset(self, state, seed):
        """回合开始：观测历史用第一帧填满；seed 决定扩散采样的噪声。"""
        self.hist = ObsHistory(state, self.cfg.n_obs_steps)
        self.state = state
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.queue = collections.deque()
        self.instruction, self.instr_vec = None, None
        self.step = self.instr_step = self.retries = 0

    def set_instruction(self, text, retry=False):
        """接受一条指令：清空动作队列，停滞检测从当前状态重新计时；观测历史保留。
        retry=True 表示重新下达同一条指令：不重置这条指令的步数计数。"""
        assert not retry or text == self.instruction, "retry 只能重新下达当前指令"
        self.instruction, self.instr_vec = text, self.encode(text)
        self.queue.clear()
        self.stall.reset(self.state)
        if retry:
            self.retries += 1
        else:
            self.instr_step = self.retries = 0

    @torch.no_grad()
    def act(self):
        """下一步动作：队列空了就用当前观测历史预测一个动作块（Ta 步）。"""
        if not self.queue:
            obs = {m: v[None].to(self.device) for m, v in self.hist.obs(self.instr_vec, self.name_emb, self.cfg).items()}
            chunk = self.policy.predict_action(obs, generator=self.gen)["action"][0].cpu().numpy()   # (Ta, 7)
            self.queue.extend(chunk)
        return self.queue.popleft()

    def observe(self, state):
        """动作执行后的新状态 → 事件或 None。"""
        self.hist.push(state)
        self.state = state
        self.step += 1
        self.instr_step += 1
        stalled = self.stall.push(state)
        kind = ("done" if self.is_done(self.instruction) else
                "timeout" if self.instr_step >= self.max_instr_steps else
                "stalled" if stalled else None)
        return Event(kind, self.instruction, self.step, self.instr_step, self.retries) if kind else None


class ScriptedPlanner:
    """写死的上层：每个任务一张固定的指令表。将来换成大模型时保持 start / on_event 两个方法。

    done → 下一条指令（表里没有了就 finish("plan_complete")）
    stalled → 重新下达同一条指令，每条指令最多 max_retries 次，之后 finish("stalled")
    timeout → finish("timeout")
    """

    def __init__(self, plans, max_retries=1):
        self.plans, self.max_retries = plans, max_retries

    def start(self, task):
        self.plan, self.stage, self.retries = list(self.plans[task]), 0, 0
        return Command("instruct", self.plan[0])

    def on_event(self, ev):
        if ev.kind == "done":
            self.stage, self.retries = self.stage + 1, 0
            if self.stage == len(self.plan):
                return Command("finish", reason="plan_complete")
            return Command("instruct", self.plan[self.stage])
        if ev.kind == "stalled" and self.retries < self.max_retries:
            self.retries += 1
            return Command("instruct", self.plan[self.stage], retry=True)
        return Command("finish", reason=ev.kind)


def run_episode(planner, mid, task, state, seed, env_step, max_total_steps=None, on_step=None):
    """一个回合：上层下达指令 → 中间层逐步执行并报告事件 → 上层回复，直到上层结束。

    env_step(action) → 新状态；on_step(event 或 None) 每一步之后调用（录视频用）。
    max_total_steps：整个回合的步数上限（保护环境自身的上限，如 LIBERO 的 1000 步），到了就结束。
    返回 {"events": [事件字典...], "finish": 结束原因, "steps": 总步数}。
    """
    mid.reset(state, seed)
    cmd, events = planner.start(task), []
    while cmd.kind == "instruct":
        mid.set_instruction(cmd.instruction, retry=cmd.retry)
        ev = None
        while ev is None:
            ev = mid.observe(env_step(mid.act()))
            if on_step is not None:
                on_step(ev)
            if ev is None and max_total_steps is not None and mid.step >= max_total_steps:
                return {"events": [asdict(e) for e in events], "finish": "max_total_steps", "steps": mid.step}
        events.append(ev)
        cmd = planner.on_event(ev)
    return {"events": [asdict(e) for e in events], "finish": cmd.reason, "steps": mid.step}


if __name__ == "__main__":
    # 自检：用一个假的"环境 + 策略"检查事件与交接逻辑，不需要 LIBERO 和 checkpoint。
    from cerebel.config import Config

    cfg = Config()

    class FakePolicy:                                   # 动作 = 常数；记录被调用了几次（= 采样了几个动作块）
        def __init__(self, v):
            self.v, self.calls = v, 0

        def predict_action(self, obs, generator=None):
            self.calls += 1
            return {"action": torch.full((1, cfg.n_action_steps, 7), self.v)}

    def state(x, obj=0.0, joint=0.0):                   # 末端在 (x, 0, 0)
        return {"obj_pos": np.full((4, 3), obj), "obj_quat": np.tile([0, 0, 0, 1.0], (4, 1)),
                "site_pos": np.zeros((7, 3)), "fixture_qpos": np.full(4, joint),
                "eef_pos": np.array([x, 0, 0.0]), "eef_quat": np.array([0, 0, 0, 1.0]), "gripper_qpos": np.zeros(2)}

    # 1. 停滞检测：不满 W 步不触发；末端、物体、关节任何一项有明显变化都不触发
    det = StallDetector(window=5, dist=0.01)
    det.reset(state(0))
    assert [det.push(state(0)) for _ in range(5)] == [False] * 4 + [True]
    det.reset(state(0))
    assert not any(det.push(state(0.003 * i)) for i in range(1, 8))          # 末端 7 步走了 2.1 厘米
    det.reset(state(0))
    assert not any(det.push(state(0, obj=0.003 * i)) for i in range(1, 8))   # 物体在动
    det.reset(state(0))
    assert not any(det.push(state(0, joint=0.003 * i)) for i in range(1, 8)) # 抽屉在动

    # 2. 两段指令的链：第一段在第 11 步完成（丢弃剩下的动作、换指令），第二段原地不动 → stalled → 重试 → 再 stalled → 失败
    texts = ["a", "b"]
    enc = {t: torch.full((512,), float(i)) for i, t in enumerate(texts)}
    x = {"n": 0}                                        # 末端走过的步数（整数，避免浮点累加误差），每步 1 毫米
    done_at = {"a": lambda: x["n"] >= 11, "b": lambda: False}
    pol = FakePolicy(0.0)
    mid = Cerebel(pol, cfg, encode=enc.__getitem__, is_done=lambda t: done_at[t](),
                  stall=StallDetector(window=20, dist=0.01))

    def env_step(a):                                    # "a" 阶段每步前进 1 毫米，"b" 阶段不动
        x["n"] += mid.instruction == "a"
        return state(0.001 * x["n"])

    planner = ScriptedPlanner({"task": texts}, max_retries=1)
    out = run_episode(planner, mid, "task", state(0), seed=0, env_step=env_step)
    kinds = [(e["kind"], e["instruction"], e["step"], e["instr_step"], e["retries"]) for e in out["events"]]
    assert kinds == [("done", "a", 11, 11, 0), ("stalled", "b", 31, 20, 0), ("stalled", "b", 51, 40, 1)], kinds
    assert out["finish"] == "stalled"
    # 动作块：a 用了 2 块（第 11 步完成，丢弃第 2 块剩下的 5 步）；b 第一次 20 步 = 3 块，重试后清空队列再 3 块
    assert pol.calls == 2 + 3 + 3, pol.calls
    assert len(mid.hist.frames) == cfg.n_obs_steps

    # 3. 超时：一直在动、永远不完成 → 第 max_instr_steps 步 timeout；重新下达不重置计数
    x["n"] = 0
    mid = Cerebel(FakePolicy(0.0), cfg, encode=enc.__getitem__, is_done=lambda t: False, max_instr_steps=30,
                  stall=StallDetector(window=20, dist=0.01))

    def moving(a):
        x["n"] += 1
        return state(0.001 * x["n"])

    out = run_episode(ScriptedPlanner({"task": ["a"]}), mid, "task", state(0), seed=0, env_step=moving)
    assert [(e["kind"], e["step"]) for e in out["events"]] == [("timeout", 30)] and out["finish"] == "timeout"
    print("runtime 自检通过：停滞检测、done 交接（丢弃动作块、保留历史）、stalled 重试一次后失败、timeout")
