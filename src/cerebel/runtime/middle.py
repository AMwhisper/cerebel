"""中间层 Cerebel：原子指令 + 数值状态 → 动作，每一步向上层报告事件（规则见 cerebel.runtime 的模块说明）。"""
import collections

import numpy as np
import torch

from cerebel.obs.libero_goal import ObsHistory, build_obs, stack_states, token_obs
from cerebel.protocols import Event, MiddleStatus, PolicyAction
from cerebel.runtime.reposition import angle_between
from cerebel.runtime.stall import StallDetector

MAX_INSTR_STEPS = 300      # 单条指令的步数上限（与 eval_libero.py 的回合上限相同）
DONE_HOLD = 1              # 完成谓词连续成立几步才报告 done；1 = 不消抖（与之前的行为完全相同）
REGION_K = 3.0             # 起始区域：距离阈值 = max(REGION_K × rms 半径, REGION_MIN)
REGION_MIN = 0.03          #   rms 半径 = √(σx² + σy² + σz²)，来自 scripts/compute_start_regions.py


class Cerebel:
    """中间层：原子指令 + 数值状态 → 动作；每一步向上层报告事件（或 None）。

    policy   TransformerDiffusionPolicy（已载入权重、eval 模式）
    encode   指令文本 → 指令向量（CLIP，512 维）
    is_done  指令文本 → 当前状态下这条指令是否完成
    """

    def __init__(self, policy, cfg, encode, is_done, name_emb=None, stall=None,
                 max_instr_steps=MAX_INSTR_STEPS, device="cpu", start_regions=None, repositioner=None,
                 region_k=REGION_K, region_min=REGION_MIN, done_hold=DONE_HOLD, obs_transform=None, check_first=False):
        """start_regions：{指令: {"pos_mean", "rms_radius", "quat_mean_xyzw", ...}}（scripts/compute_start_regions.py），
        给了才检查起始区域；repositioner：给了才在区域外时移位（否则只记录距离）。
        done_hold：完成谓词连续成立几步才报告 done；obs_transform：只作用于策略输入的观测变换（见模块说明）。
        check_first：回合的第一条指令也检查起始区域（默认 False：评估回合都从初始姿态开始；
        交互模式里每个目标接着上一个目标的结束状态做，机械臂可能停在任何地方，要设 True）。"""
        assert done_hold >= 1, done_hold
        self.policy, self.cfg, self.encode, self.is_done = policy, cfg, encode, is_done
        self.name_emb, self.device = name_emb, torch.device(device)
        self.stall = stall or StallDetector()
        self.max_instr_steps = max_instr_steps
        self.start_regions, self.repositioner = start_regions, repositioner
        self.region_k, self.region_min = region_k, region_min
        self.done_hold, self.obs_transform = done_hold, obs_transform
        self.check_first = check_first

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
        switching = mode == "new" and (self.instruction is not None or self.check_first)   # 切换到新指令（回合的第一条只在 check_first 时算）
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

    def status(self):
        """此刻的状态快照（MiddleStatus，副本）：运行入口记录和显示用，不必读内部属性。"""
        return MiddleStatus(step=self.step, instruction=self.instruction, instr_step=self.instr_step,
                            retries=self.retries, repositioning=self.repositioning,
                            reposition_phase=self.repositioner.phase_name if self.repositioning else None,
                            start_checks=[dict(c) for c in self.start_checks])

    @torch.no_grad()
    def act(self):
        """下一步动作命令：移位中是 Repositioner 的 EefDelta；否则是策略的 PolicyAction（队列空了就用当前观测历史
        预测一个动作块，Ta 步）。换算成环境的控制命令由运行循环里的控制适配层做（cerebel.control）。"""
        if self.repositioning:
            return self.repositioner.action(self.state)
        if not self.queue:
            obs = {m: v[None].to(self.device) for m, v in self.policy_obs().items()}
            chunk = self.policy.predict_action(obs, generator=self.gen)["action"][0].cpu().numpy()   # (Ta, 7)
            self.queue.extend(chunk)
        return PolicyAction(self.queue.popleft())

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
