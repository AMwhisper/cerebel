"""Cerebel 运行时：上层与中间层之间的事件接口，以及把两者和环境连起来跑一个回合的循环。

    上层 Planner                       中间层 Cerebel                         环境
    start(task) ── Command ──▶ set_instruction(text, mode)
                               act() ──────────── 动作 ───────────────▶ step(action)
                               observe(state) ◀── 数值状态（快感知 + 本体）──┘
    on_event(Event) ◀── 事件 ── done / stalled / timeout / reposition（每一步检查；没有事件时不打扰上层）
    on_tick(step)   ◀── 每 tick_every 步一次：上层的慢环（约 1 Hz），用上层自己的感知检查世界（如前置条件）
         └── Command：continue（不采取行动）/ instruct（新指令、重新下达、回到被打断的指令）/ finish（结束）

接口按"将来接大模型"设计：
  - 上层只看到事件（Event）和自己的感知，回复命令（Command），不接触动作和中间层的数值状态。
    将来换成大模型时，事件和 on_tick 就是它收到的消息，Command 就是它的回复；现在用 ScriptedPlanner 写死。
  - 中间层只对当前原子指令负责：执行它，并报告完成 / 停滞 / 超时。整个任务是否完成由上层决定。
  - 完成判断由外部注入（is_done）：v0 用 LIBERO 的 BDDL 谓词（仿真真值），将来可换成视觉判断。
  - 上层的感知（ScriptedPlanner 的 check，用来判断前置条件）也由外部注入：v0 同样用仿真谓词（真值），将来换成视觉判断。
  - 指令文本 → 向量由外部注入（encode）：v0 查 checkpoint 里的 CLIP 向量表，将来可直接用 CLIP 编码任意措辞。

中间层的规则：
  - 切换指令时丢弃动作队列里剩下的动作；观测历史始终保留（不重新用第一帧填充）。
  - 起始区域（给了 start_regions 时）：切换到下一条新指令前，检查末端离该指令起始位置均值的距离；
    超过 max(region_k × rms 半径, region_min) 且给了 repositioner 时，先用固定的 OSC 动作把末端移到起始区域
    （Repositioner：夹爪张开，抬升 → 水平移动 → 下降 → 调整朝向，不学习），完成后报告 reposition 事件，再开始执行指令。
    移位的步数不计入这条指令的步数。回合的第一条指令不检查。
  - done 消抖（done_hold）：完成谓词连续成立 done_hold 步才报告 done（默认 1 = 第一次成立就报告，与之前完全相同）。
    谓词中途变假，计数清零。作用：物体刚放上去还在晃时不急着交接（C3 的酒瓶放上酒架后又掉下来）。
  - 观测变换（obs_transform）：只改变策略看到的观测，不改变完成判断、停滞检测、起始区域检查用的真实状态。
    签名 obs_transform(state, instruction) → state，必须返回新字典、不改原状态。默认 None（不变换）。
    v0 只用于诊断实验（如把旋钮置 0，检验 C2 失败是否因为旋钮超出训练范围），不是修复手段。
  - timeout：一条指令执行满 max_instr_steps 步。重新下达（retry）、被打断后回来（resume）都不重置这条指令的计数。
  - stalled：报告一次后停滞检测从当前状态重新计时（仍然不动时每 W 步再报告一次）。
  - 同一步里同时满足时，done 优先于 timeout，timeout 优先于 stalled。
"""
import collections
from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from cerebel.data.libero_goal import ObsHistory, build_obs, stack_states, token_obs

# 停滞检测的默认参数，由 scripts/calibrate_stall.py 在 550 段示教上校准（示教都是成功的，任何触发都是误报）：
# W ∈ {20, 40, 60}、D ∈ {0.5, 1, 2} 厘米中，W = 20 在三个 D 下都有误报（1 / 2 / 21 段），W = 40、60 全部为 0；
# 取误报为 0 且最灵敏的（W 最小，再取 D 最大）。W = 40 时零误报的 D 最大可到 3.74 厘米，2 厘米留有余量。
STALL_WINDOW = 40          # W：最近 W 步（20 Hz 下 2 秒）
STALL_DIST = 0.02          # D：末端在 W 步内的移动范围（米）
STALL_OBJ_TOL = 0.01       # 物体位置"没有明显变化"：每个物体 W 步内的移动范围 < 1 厘米
STALL_JOINT_TOL = 0.01     # 设施关节"没有明显变化"：每个关节 W 步内 max − min < 0.01（抽屉为米，旋钮为弧度）
MAX_INSTR_STEPS = 300      # 单条指令的步数上限（与 eval_libero.py 的回合上限相同）
DONE_HOLD = 1              # 完成谓词连续成立几步才报告 done；1 = 不消抖（与之前的行为完全相同）
TICK_EVERY = 20            # 上层慢环的周期：每 20 步（20 Hz 下 1 秒）调用一次 on_tick
REGION_K = 3.0             # 起始区域：距离阈值 = max(REGION_K × rms 半径, REGION_MIN)
REGION_MIN = 0.03          #   rms 半径 = √(σx² + σy² + σz²)，来自 scripts/compute_start_regions.py


@dataclass
class Event:
    """中间层 → 上层。"""
    kind: str              # "done"：完成谓词成立；"stalled"：停滞；"timeout"：超过步数上限；"reposition"：移到起始区域完成
    instruction: str       # 当前指令
    step: int              # 回合总步数（事件发生在第几步之后）
    instr_step: int        # 这条指令已执行的步数（含重新下达、被打断前的步数）
    retries: int           # 这条指令已经重新下达过几次
    info: dict = None      # 附加信息（reposition：移位前后的距离、朝向误差、各相步数）


@dataclass
class Command:
    """上层 → 中间层。"""
    kind: str              # "instruct"：执行 instruction；"continue"：不采取行动；"finish"：结束回合
    instruction: str = None
    mode: str = "new"      # instruct 的方式：new 新指令（步数从 0 计）/ retry 重新下达当前指令（清空动作队列、重新采样）
                           #               / resume 回到被插入指令打断的指令（步数接着被打断前的计数）
    reason: str = ""       # finish 的原因（plan_complete / stalled / timeout / max_total_steps），或 instruct 的原因


CONTINUE = Command("continue")


def motion_range(x):
    """窗口内的移动范围：[W+1, ..., 3] 位置 → 包围盒对角线长度 ‖max − min‖（对最后一维求范数）。"""
    return np.linalg.norm(x.max(axis=0) - x.min(axis=0), axis=-1)


class StallDetector:
    """停滞检测：最近 W 步内（W+1 个状态）同时满足
        末端移动范围 < D，
        每个物体的移动范围 < obj_tol，
        每个设施关节 max − min < joint_tol。
    移动范围 = 位置包围盒的对角线长度。所有物体、所有关节用同一个规则，不区分是哪个物体。
    reset 之后满 W 步才可能触发（指令开始、重新下达、报告过一次停滞时 reset）。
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


def angle_between(q1, q2):
    """两个 xyzw 四元数之间的夹角（弧度）。"""
    return float((Rotation.from_quat(q1) * Rotation.from_quat(q2).inv()).magnitude())


class Repositioner:
    """把末端移到一条指令的起始区域：固定的 OSC 增量动作，不学习。夹爪始终张开。

      lift     末端升到 max(当前高度, 目标高度)，水平位置不动
      move_xy  水平移到目标的 xy，高度不变
      lower    降到目标高度（开始时比目标高才有动作）
      rotate   转到目标朝向，位置保持在目标
    前三相保持开始时的朝向。每一相在误差 < pos_tol（rotate：夹角 < ang_tol）或满 max_phase_steps 步后进入下一相。
    已知局限：OSC 只控制末端、不控制关节构型。从手伸得很远的姿态（如"打开中层抽屉"结束时）往回收，
    可能把肘关节拉直到限位（奇异位形）而卡住，到不了起始区域；结果里记录移位后的距离（见 CLAUDE.md）。
    每步的位置增量 = 误差（模长最多 max_speed 米），旋转增量 = 轴角误差（最多 max_rot 弧度，世界坐标系左乘，
    与 robosuite OSC 的 set_goal_orientation 一致），再按 OSC 的动作尺度换算：动作 1.0 对应 pos_scale 米 / rot_scale 弧度。
    状态里的 eef_quat 与目标朝向来自同一个量（robot0_eef_quat），它与 OSC 控制的坐标系之间的固定偏差在相对旋转里抵消。
    """
    PHASES = ("lift", "move_xy", "lower", "rotate")

    def __init__(self, pos_scale, rot_scale, max_speed=0.05, max_rot=0.5, pos_tol=0.005,
                 ang_tol=np.radians(2.0), max_phase_steps=60):
        self.pos_scale, self.rot_scale = pos_scale, rot_scale
        self.max_speed, self.max_rot, self.pos_tol, self.ang_tol = max_speed, max_rot, pos_tol, ang_tol
        self.max_phase_steps = max_phase_steps

    def params(self):
        return {k: float(getattr(self, k)) for k in
                ("pos_scale", "rot_scale", "max_speed", "max_rot", "pos_tol", "ang_tol", "max_phase_steps")}

    def start(self, state, target_pos, target_quat):
        """开始移位。返回 False 表示已经在目标处（不需要动作）。"""
        self.target_pos, self.target_quat = np.asarray(target_pos, float), np.asarray(target_quat, float)
        p = state["eef_pos"]
        self.hold_xy, self.hold_z = p[:2].copy(), max(p[2], self.target_pos[2])
        self.hold_quat = state["eef_quat"].copy()
        self.phase, self.phase_steps, self.steps = 0, 0, {k: 0 for k in self.PHASES}
        return not self._advance(state)

    @property
    def phase_name(self):
        return self.PHASES[self.phase] if self.phase < len(self.PHASES) else "finished"

    def _goal(self):
        """当前相的目标位置与目标朝向。"""
        t = self.target_pos
        return {"lift": (np.r_[self.hold_xy, self.hold_z], self.hold_quat),
                "move_xy": (np.r_[t[:2], self.hold_z], self.hold_quat),
                "lower": (t, self.hold_quat),
                "rotate": (t, self.target_quat)}[self.phase_name]

    def _reached(self, state):
        p, (g, gq) = state["eef_pos"], self._goal()
        name = self.phase_name
        if name in ("lift", "lower"):
            return abs(p[2] - g[2]) < self.pos_tol
        if name == "move_xy":
            return np.linalg.norm(p[:2] - g[:2]) < self.pos_tol
        return angle_between(gq, state["eef_quat"]) < self.ang_tol

    def _advance(self, state):
        """跳过已经达到的相（或步数用完的相）；全部完成时返回 True。"""
        while self.phase < len(self.PHASES) and (self._reached(state) or self.phase_steps >= self.max_phase_steps):
            self.phase, self.phase_steps = self.phase + 1, 0
        return self.phase >= len(self.PHASES)

    def action(self, state):
        """当前相的 7 维 OSC 动作：[Δ位置 3, Δ朝向（轴角）3, 夹爪 -1（张开）]。"""
        g, gq = self._goal()
        dp = g - state["eef_pos"]
        n = np.linalg.norm(dp)
        dp = dp if n <= self.max_speed else dp * self.max_speed / n
        dr = (Rotation.from_quat(gq) * Rotation.from_quat(state["eef_quat"]).inv()).as_rotvec()
        a = np.linalg.norm(dr)
        dr = dr if a <= self.max_rot else dr * self.max_rot / a
        return np.r_[dp / self.pos_scale, dr / self.rot_scale, -1.0]

    def update(self, state):
        """执行一步之后调用：计数，必要时进入下一相；全部完成时返回 True。"""
        self.steps[self.phase_name] += 1
        self.phase_steps += 1
        return self._advance(state)


class Cerebel:
    """中间层：原子指令 + 数值状态 → 动作；每一步向上层报告事件（或 None）。

    policy   TransformerDiffusionPolicy（已载入权重、eval 模式）
    encode   指令文本 → 指令向量（CLIP，512 维）
    is_done  指令文本 → 当前状态下这条指令是否完成
    """

    def __init__(self, policy, cfg, encode, is_done, name_emb=None, stall=None,
                 max_instr_steps=MAX_INSTR_STEPS, device="cpu", start_regions=None, repositioner=None,
                 region_k=REGION_K, region_min=REGION_MIN, done_hold=DONE_HOLD, obs_transform=None):
        """start_regions：{指令: {"pos_mean", "rms_radius", "quat_mean_xyzw", ...}}（scripts/compute_start_regions.py），
        给了才检查起始区域；repositioner：给了才在区域外时移位（否则只记录距离）。
        done_hold：完成谓词连续成立几步才报告 done；obs_transform：只作用于策略输入的观测变换（见模块说明）。"""
        assert done_hold >= 1, done_hold
        self.policy, self.cfg, self.encode, self.is_done = policy, cfg, encode, is_done
        self.name_emb, self.device = name_emb, torch.device(device)
        self.stall = stall or StallDetector()
        self.max_instr_steps = max_instr_steps
        self.start_regions, self.repositioner = start_regions, repositioner
        self.region_k, self.region_min = region_k, region_min
        self.done_hold, self.obs_transform = done_hold, obs_transform

    def reset(self, state, seed):
        """回合开始：观测历史用第一帧填满；seed 决定扩散采样的噪声。"""
        self.hist = ObsHistory(state, self.cfg.n_obs_steps)
        self.state = state
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.queue = collections.deque()
        self.instruction, self.instr_vec = None, None
        self.step = self.instr_step = self.retries = 0
        self.done_count = 0                                 # 完成谓词已经连续成立了几步（消抖用）
        self.saved = {}                                     # 被打断的指令 → (已执行步数, 重新下达次数)
        self.repositioning = False
        self.start_checks = []                              # 每次切换到新指令时的起始区域检查（含移位结果）

    def check_start(self, text):
        """当前末端离指令 text 起始区域的距离、阈值、朝向夹角。"""
        r = self.start_regions[text]
        d = float(np.linalg.norm(self.state["eef_pos"] - np.asarray(r["pos_mean"])))
        thr = max(self.region_k * r["rms_radius"], self.region_min)
        return {"instruction": text, "step": self.step, "dist": d, "threshold": thr,
                "ang_deg": float(np.degrees(angle_between(r["quat_mean_xyzw"], self.state["eef_quat"]))),
                "outside": d > thr, "repositioned": False}

    def set_instruction(self, text, mode="new"):
        """接受一条指令：清空动作队列，停滞检测从当前状态重新计时；观测历史保留。
        mode：new（步数从 0 计）/ retry（重新下达当前指令，步数接着算）/ resume（回到被打断的指令，步数接着被打断前的计数）。"""
        assert mode in ("new", "retry", "resume"), mode
        assert mode != "retry" or text == self.instruction, "retry 只能重新下达当前指令"
        switching = mode == "new" and self.instruction is not None   # 切换到下一条新指令（回合的第一条不算）
        if self.instruction is not None and mode != "retry":
            self.saved[self.instruction] = (self.instr_step, self.retries)
        steps, retries = {"new": (0, 0), "retry": (self.instr_step, self.retries + 1)}.get(mode) or self.saved[text]
        self.instruction, self.instr_vec = text, self.encode(text)
        self.instr_step, self.retries = steps, retries
        self.queue.clear()
        self.stall.reset(self.state)
        self.done_count = 0                                 # 换了指令，消抖重新计数
        self.repositioning = False
        if switching and self.start_regions is not None:
            chk = self.check_start(text)
            self.start_checks.append(chk)
            if chk["outside"] and self.repositioner is not None:
                r = self.start_regions[text]
                self.repositioning = self.repositioner.start(self.state, r["pos_mean"], r["quat_mean_xyzw"])

    @torch.no_grad()
    def act(self):
        """下一步动作：移位中用 Repositioner 的固定动作；否则队列空了就用当前观测历史预测一个动作块（Ta 步）。"""
        if self.repositioning:
            return self.repositioner.action(self.state)
        if not self.queue:
            obs = {m: v[None].to(self.device) for m, v in self.policy_obs().items()}
            chunk = self.policy.predict_action(obs, generator=self.gen)["action"][0].cpu().numpy()   # (Ta, 7)
            self.queue.extend(chunk)
        return self.queue.popleft()

    def policy_obs(self):
        """策略输入的模态字典（未加 batch 维）。没有 obs_transform 时与 ObsHistory.obs 是同一条路径、逐位相同；
        有的话，对历史里的每一帧按"当前指令"做变换后再走同一条路径（变换在取用时做，历史里存的始终是真实状态）。"""
        if self.obs_transform is None:
            return self.hist.obs(self.instr_vec, self.name_emb, self.cfg)
        frames = [self.obs_transform(f, self.instruction) for f in self.hist.frames]
        return token_obs(build_obs(stack_states(frames)), self.instr_vec, self.name_emb, self.cfg)

    def observe(self, state):
        """动作执行后的新状态 → 事件或 None。"""
        self.hist.push(state)
        self.state = state
        self.step += 1
        if self.repositioning:                              # 移位中：不检查完成、停滞、超时，也不计入指令步数
            if not self.repositioner.update(state):
                return None
            self.repositioning = False
            chk = self.start_checks[-1]
            after = self.check_start(self.instruction)
            chk.update(repositioned=True, dist_after=after["dist"], ang_after_deg=after["ang_deg"],
                       steps=sum(self.repositioner.steps.values()), phase_steps=dict(self.repositioner.steps))
            self.stall.reset(state)                         # 指令从这里才真正开始
            return Event("reposition", self.instruction, self.step, 0, self.retries, dict(chk))
        self.instr_step += 1
        stalled = self.stall.push(state)
        self.done_count = self.done_count + 1 if self.is_done(self.instruction) else 0   # 消抖：中途变假就清零
        kind = ("done" if self.done_count >= self.done_hold else
                "timeout" if self.instr_step >= self.max_instr_steps else
                "stalled" if stalled else None)
        if kind == "stalled":
            self.stall.reset(state)                         # 报告一次后重新计时
        return Event(kind, self.instruction, self.step, self.instr_step, self.retries) if kind else None


class ScriptedPlanner:
    """写死的上层：每个任务一张固定的计划 [(指令, 前置条件或 None), ...]。将来换成大模型时保持 start / on_event / on_tick。

    done      → 计划的下一步（没有了就 finish("plan_complete")）；插入的指令完成后回到被打断的指令（resume）
    stalled   → on_stall="report"：只记录，不采取行动；on_stall="retry"：重新下达同一条，最多 max_retries 次，之后判失败
    timeout   → on_timeout="finish"（默认）：finish("timeout")；on_timeout="reissue"：以 new 模式重新下达同一条（新的步数预算，
                切换时照常检查起始区域），最多 max_reissues 次（done 之后重新计数），再次 timeout 才判失败；
                与 LLMPlanner 里"timeout 后重选同一条"的映射相同
    on_tick   → check 不为 None 时检查当前计划步骤的前置条件（check(谓词) → bool 是上层的感知，v0 用仿真谓词）；
                不成立就插入 restore 表里能恢复它的指令，完成后回到原指令；每个回合最多插入 max_inserts 次。
                正在执行插入的指令时不检查。
    trace 记录上层的每个决定（阶段开始 / 完成、插入、回到原指令、前置条件不成立、停滞报告、结束），供分析用。
    """

    def __init__(self, plans, on_stall="report", max_retries=1, check=None, restore=(), max_inserts=2,
                 on_timeout="finish", max_reissues=1):
        assert on_stall in ("report", "retry"), on_stall
        assert on_timeout in ("finish", "reissue"), on_timeout
        self.plans, self.on_stall, self.max_retries = plans, on_stall, max_retries
        self.on_timeout, self.max_reissues = on_timeout, max_reissues
        self.check, self.restore, self.max_inserts = check, list(restore), max_inserts

    def _log(self, step, what, **kw):
        self.trace.append({"step": step, "what": what, **kw})

    def start(self, task):
        self.plan = [(p, None) if isinstance(p, str) else tuple(p) for p in self.plans[task]]
        self.stage, self.retries, self.inserts, self.reissues = 0, 0, 0, 0
        self.stack = []                                     # 被插入的指令打断的计划指令
        self.current = self.plan[0][0]
        self.trace = []
        self._log(0, "stage_start", stage=0, instruction=self.current)
        return Command("instruct", self.current)

    @property
    def inserted(self):
        """当前在执行的是不是插入的指令。"""
        return bool(self.stack)

    def on_event(self, ev):
        if ev.kind == "done":
            self.retries = 0
            self.reissues = 0
            if self.stack:                                  # 插入的指令完成 → 回到被打断的指令
                self.current = self.stack.pop()
                self._log(ev.step, "resume", stage=self.stage, instruction=self.current)
                return Command("instruct", self.current, mode="resume")
            self._log(ev.step, "stage_done", stage=self.stage, instruction=self.current)
            self.stage += 1
            if self.stage == len(self.plan):
                self._log(ev.step, "finish", reason="plan_complete")
                return Command("finish", reason="plan_complete")
            self.current = self.plan[self.stage][0]
            self._log(ev.step, "stage_start", stage=self.stage, instruction=self.current)
            return Command("instruct", self.current)
        if ev.kind == "reposition":                         # 中间层移到了起始区域：只记录
            self._log(ev.step, "reposition", stage=self.stage, instruction=ev.instruction,
                      dist=ev.info["dist"], dist_after=ev.info["dist_after"], steps=ev.info["steps"])
            return CONTINUE
        if ev.kind == "stalled":
            if self.on_stall == "report":
                self._log(ev.step, "stalled", stage=self.stage, instruction=ev.instruction, action="none")
                return CONTINUE
            if self.retries < self.max_retries:
                self.retries += 1
                self._log(ev.step, "stalled", stage=self.stage, instruction=ev.instruction, action="retry")
                return Command("instruct", self.current, mode="retry")
        if ev.kind == "timeout" and self.on_timeout == "reissue" and self.reissues < self.max_reissues:
            self.reissues += 1                              # 超时后重新下达同一条（new：新的步数预算）
            self._log(ev.step, "timeout", stage=self.stage, instruction=ev.instruction, action="reissue")
            return Command("instruct", self.current, mode="new", reason="reissue")
        self._log(ev.step, "finish", reason=ev.kind)
        return Command("finish", reason=ev.kind)

    def on_tick(self, step):
        if self.check is None or self.stack:                # 不监控；或正在执行插入的指令（它没有前置条件）
            return CONTINUE
        pre = self.plan[self.stage][1]
        if pre is None or self.check(pre):
            return CONTINUE
        act = self.inserts < self.max_inserts
        fix = next((t for p, t in self.restore if p == pre), None) if act else None
        self._log(step, "precondition_false", stage=self.stage, precondition=pre, inserted=fix)
        if fix is None:                                     # 插入次数用完（或没有能恢复它的指令）：只记录
            return CONTINUE
        self.inserts += 1
        self.stack.append(self.current)
        self.current = fix
        return Command("instruct", fix, reason="precondition")


def run_episode(planner, mid, task, state, seed, env_step, tick_every=TICK_EVERY, max_total_steps=None, on_step=None):
    """一个回合：上层下达指令 → 中间层逐步执行并报告事件 → 上层回复，直到上层结束。

    每一步：执行动作 → 有事件就交给上层（on_event）→ 每 tick_every 步调用一次上层的 on_tick → on_step(事件或 None,
    本步上层发出的非 continue 命令)。env_step(action) → 新状态。
    max_total_steps：整个回合的步数上限（保护环境自身的上限，如 LIBERO 的 1000 步），到了就结束。
    返回 {"events": 事件, "commands": 上层的命令（含发出时的步数）, "finish": 结束原因, "steps": 总步数}。
    """
    mid.reset(state, seed)
    events, commands, finish = [], [], None

    def apply(cmd):
        nonlocal finish
        if cmd.kind == "continue":
            return
        commands.append({"step": mid.step, **asdict(cmd)})
        if cmd.kind == "finish":
            finish = cmd.reason
        else:
            mid.set_instruction(cmd.instruction, mode=cmd.mode)

    apply(planner.start(task))
    while finish is None:
        ev = mid.observe(env_step(mid.act()))
        issued = []
        if ev is not None:
            events.append(ev)
            issued.append(planner.on_event(ev))
            apply(issued[-1])
        if finish is None and tick_every and mid.step % tick_every == 0:
            issued.append(planner.on_tick(mid.step))
            apply(issued[-1])
        if on_step is not None:
            on_step(ev, [c for c in issued if c.kind != "continue"])
        if finish is None and max_total_steps is not None and mid.step >= max_total_steps:
            finish = "max_total_steps"
    return {"events": [asdict(e) for e in events], "commands": commands, "finish": finish, "steps": mid.step}


if __name__ == "__main__":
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

    out = run_episode(ScriptedPlanner({"task": ["a", "b"]}, on_stall="retry"), mid, "task", state(0), 0, env_step)
    assert summary(out) == [("done", "a", 11, 11, 0), ("stalled", "b", 31, 20, 0), ("stalled", "b", 51, 40, 1)], summary(out)
    assert out["finish"] == "stalled"
    assert pol.calls == 2 + 3 + 3, pol.calls            # a：2 块（丢弃第 2 块剩下的 5 步）；b：20 步 3 块，重新下达后再 3 块
    assert len(mid.hist.frames) == cfg.n_obs_steps

    # 3. report 模式：stalled 只报告、不打断（不重新采样），每 W 步报告一次，直到 timeout
    x["n"], pol = 0, FakePolicy()
    mid = Cerebel(pol, cfg, encode=enc.__getitem__, is_done=lambda t: done_at[t](), max_instr_steps=50,
                  stall=StallDetector(window=20, dist=0.01))
    out = run_episode(ScriptedPlanner({"task": ["a", "b"]}), mid, "task", state(0), 0, env_step)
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
    out = run_episode(planner, mid, "task", state(0), 0, env_step2, tick_every=4)
    # 第 5 步 a 完成 → b；第 12 步（b 的第 7 步）门被关，第 12 步正好是 tick → 插入 a；第 17 步 a 完成 → 回到 b（第 7 步）；b 再走 23 步
    assert summary(out) == [("done", "a", 5, 5, 0), ("done", "a", 17, 5, 0), ("done", "b", 40, 30, 0)], summary(out)
    assert [(c["step"], c["kind"], c["instruction"], c["mode"]) for c in out["commands"]] == [
        (0, "instruct", "a", "new"), (5, "instruct", "b", "new"), (12, "instruct", "a", "new"),
        (17, "instruct", "b", "resume"), (40, "finish", None, "new")], out["commands"]
    assert out["finish"] == "plan_complete" and planner.inserts == 1

    # 5. 最多插入 2 次：门在 b 的第 7、14、21 步各被关一次 → 前两次插入 a，第三次只记录；之后门一直关着，b 照常执行到完成
    w.update(door=False, a=0, b=0, close_at={7, 14, 21})
    mid, planner = mk_mid(), mk_planner()
    out = run_episode(planner, mid, "task", state(0), 0, env_step2, tick_every=4)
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

    out = run_episode(ScriptedPlanner({"task": ["a"]}), mid, "task", state(0), 0, moving)
    assert [(e["kind"], e["step"]) for e in out["events"]] == [("timeout", 30)] and out["finish"] == "timeout"
    # 6b. on_timeout="reissue"：第一次 timeout 后以 new 模式重新下达同一条（步数从 0 计），第二次 timeout 才结束；
    #     a 完成后计数清零，b 也能重下一次
    x["n"] = 0
    mid = Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: False, max_instr_steps=30,
                  stall=StallDetector(window=20, dist=0.01))
    out = run_episode(ScriptedPlanner({"task": ["a"]}, on_timeout="reissue"), mid, "task", state(0), 0, moving)
    assert [(e["kind"], e["step"], e["instr_step"]) for e in out["events"]] == [("timeout", 30, 30), ("timeout", 60, 30)]
    assert [(c["step"], c["kind"], c["mode"], c["reason"]) for c in out["commands"]] == [
        (0, "instruct", "new", ""), (30, "instruct", "new", "reissue"), (60, "finish", "new", "timeout")], out["commands"]
    x["n"] = 0
    done_a = {"a": lambda: x["n"] >= 40, "b": lambda: False}          # a 第一次超时（第 30 步），重下后第 40 步完成
    mid = Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: done_a[t](), max_instr_steps=30,
                  stall=StallDetector(window=20, dist=0.01))
    out = run_episode(ScriptedPlanner({"task": ["a", "b"]}, on_timeout="reissue"), mid, "task", state(0), 0, moving)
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
                  repositioner=Repositioner(0.05, 0.5), stall=StallDetector(window=1000))
    out = run_episode(ScriptedPlanner({"task": ["a", "b"]}), mid, "task", kstate(), 0, kin_step)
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
                  repositioner=Repositioner(0.05, 0.5), stall=StallDetector(window=1000))
    out = run_episode(ScriptedPlanner({"task": ["a", "b"]}), mid, "task", kstate(), 0, kin_step)
    assert [e["kind"] for e in out["events"]] == ["done", "done"] and not mid.start_checks[0]["outside"]

    # 8. done 消抖：a 的完成谓词在第 11 步成立、第 12 步变假（物体晃了一下）、第 13 步起一直成立。
    #    done_hold=1：第 11 步就报告（与之前相同）；done_hold=3：第 12 步清零，第 13、14、15 步连续成立 → 第 15 步报告
    flicker = lambda n: n >= 11 and n != 12
    for hold, expect in ((1, 11), (3, 15)):
        x["n"] = 0
        mid = Cerebel(FakePolicy(), cfg, encode=enc.__getitem__, is_done=lambda t: flicker(x["n"]), done_hold=hold,
                      stall=StallDetector(window=1000))
        out = run_episode(ScriptedPlanner({"task": ["a"]}), mid, "task", state(0), 0, moving)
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
    out = run_episode(ScriptedPlanner({"task": ["a", "b"]}), mid, "task", state(0, joint=0.8), 0,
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
    print("runtime 自检通过：停滞检测；done 交接（丢弃动作块、保留历史）；stalled 的 retry / report 两种处理；"
          "前置条件监控（插入、回到原指令、步数接着算、最多插入 2 次）；timeout（含超时后重下一次）；起始区域检查与移位；"
          "done 消抖；观测变换只作用于策略输入")