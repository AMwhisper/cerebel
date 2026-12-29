"""东西被挪开了，边走边对，每一步重新量：套在执行器外面的一层（设计和次序见 docs/gen2/in_flow.md）。默认不装；不套就和现在完全一样。

    mid = Follow(执行器, table={整句: Row(...)}, rates=Rates(...), max_pos=..., max_rot=..., ...)      # Pausable 的子类，别的参数照旧
    class Both(Follow, Waiting): pass                              # 要和 Pausable 的别的子类合着用，写在它前面
这里不认物体、不认句子：哪句查哪一行、老地方、所有的数都由外面给。策略还照老路走，手和东西的偏差由这里在命令上补，喂给策略的减回老地方。

账（Ledger），只看水平两维，单位米
  B 已经多发的最后一共会走多少；w 这一步多走多少；S 到现在多走了多少；o 要抓的那样喂的时候减多少；aim 要凑到的；away 目的地那几行喂的时候减多少
  每步多发 a（归一化，最多 push）：d = unit·a，B += d，w = keep·w + get·d，S += w；拿起来以后 o += w
  偏差 = 现在的水平位置 − 老地方。去抓的时候 aim 是要抓的，拿起来的那一刻换成目的地的
  门 door  开着才量：离上次认的（seen）超过 dead 就认现在的。去抓：这一句最近一条策略发的爪子命令是合，或者手离要抓的（三维）不到 near，就关；拿着走：已经永久不加，或者拿着的离目的地不到 next，就关。关了不再开，只有拿起来换目标、拿着换地方的时候重新判
外面补的六条
  开账      每句第一次叫策略以前。空手的从零开始；手里有东西的（里面报过拿稳，held）手和东西的账接着用，只把目的地换成这句的，重新量，量完马上看门
  不是策略发的命令（停住、停着等、停满、抬手、移位）一点都不加；发以前把还没走完的划掉：B = S，w = 0。照旧量，门开着就认；拿没拿起来只在策略发命令的步上看
  继续的那一刻补量一次：停的是正在照策略做的那句，接着做的还是它。没合过爪的看要抓的，拿起来了、没张过爪的看目的地；离停下那一刻、离上次认的都超过 dead 才补。门不改
  出界      只在开账时判：水平离老地方超过 far，或者高低差超过 tall，这样东西这一句当没偏，后来也不量
  表里没有的句子不管：喂真的，命令一个数都不碰
真的历史、当前状态、随机流一个数都不改；喂的是抄一份再减。diary 记每件事发生在第几步，给记录用。
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from cerebel.obs.libero_goal import build_obs, stack_states, token_obs
from cerebel.protocols import PolicyAction
from cerebel.runtime.pause import Pausable
from cerebel.runtime.pickwait import ACT

THING, GOAL = "thing", "goal"
FRAMES = 2                                                          # 历史里几帧；账是照两帧写的


@dataclass(frozen=True)
class Row:
    """一句话的那一行。goal：(状态里哪一项, 哪几行)，第一行是参考点，别的一起减。old：要抓的、目的地两个老地方 (x, y)；high：两个老高度。米。"""
    thing: int                                                      # 要抓的在 obj_pos 里第几行
    goal: tuple
    old: tuple
    high: tuple


@dataclass(frozen=True)
class Rates:
    """手的脾气和几条线。没有默认值：都是照某一只手量的，由配置写明。"""
    reach: float                                                    # 命令 ±1 是几米：账照它量的，对不上就不装
    unit: float                                                     # 归一化的命令 1 = 手最后多走几米
    push: float                                                     # 每步最多多发多少（归一化）
    done: float                                                     # 还欠不到几米就算加完
    keep: float                                                     # 每步留着几成没走
    get: float                                                      # 每步走掉几成
    near: float                                                     # 去抓：手离要抓的不到几米就关门
    next: float                                                     # 拿着走：离目的地不到几米就关门
    dead: float                                                     # 动了几米以上才算动
    lift: float                                                     # 比开账时高几米以上算拿起来
    grip: float                                                     # 而且两指还隔着几米以上
    far: float                                                      # 开账时水平离老地方超过几米算出界
    tall: float                                                     # 高低差超过几米算出界


size = lambda v: np.hypot(v[0], v[1])


class Ledger:
    """只算账，不知道外面是谁。step 都是从 1 数的第几步；还没走的那一步是已经走完的步数 + 1。"""

    def __init__(self, rates):
        self.r = rates
        self.clear()

    def clear(self):
        zero = np.zeros(2)
        self.row, self.out = None, (False, False)                   # 查到的那一行；要抓的、目的地出没出界
        self.B = self.w = self.S = self.o = self.aim = self.away = self.u = self.a = self.seen = zero
        self.low, self.grip, self.closed = 0.0, 0.0, False          # 开账时要抓的有多高；这一句最近一条策略发的爪子命令；策略发过合没有
        self.lifted = self.over = None                              # 第几步拿起来；第几步起永久不加
        self.door, self.mended = False, False                       # 门；这一步是不是刚补量过
        self.marks, self.goals = deque([(zero, zero)] * FRAMES, maxlen=FRAMES), deque([zero] * FRAMES, maxlen=FRAMES)      # 历史里每一帧自己的 (S, o)、目的地减数
        self.new, self.live = 0, False                              # 这一步认了没有：0 没有、1 照旧认、2 继续时补、3 两样都有；这一步的账是不是当前这句的，而且在表里
        self.diary = []

    # ---------------- 量 ----------------
    def thing(self, state):
        return state["obj_pos"][self.row.thing]

    def goal(self, state):
        key, rows = self.row.goal
        return state[key][rows[0]]

    def off(self, i, at):
        """偏差；出界的当没偏。"""
        return np.zeros(2) if self.out[i] else at[:2] - np.asarray(self.row.old[i])

    def beyond(self, i, at):
        return bool(size(at[:2] - np.asarray(self.row.old[i])) > self.r.far or abs(at[2] - self.row.high[i]) > self.r.tall)

    def note(self, step, what, **kw):
        self.diary.append({"step": step, "what": what, **kw})

    # ---------------- 开账 ----------------
    def open(self, row, text, state, carried, step):
        """step：已经走完几步。"""
        if not carried or row is None:
            self.B = self.w = self.S = np.zeros(2)
            self.lifted = None
        self.row, self.over, self.closed, self.grip = row, None, False, 0.0
        if row is None:
            return self.note(step, "open", text=text, carried=carried, out=None)
        held, goal = self.thing(state), self.goal(state)
        self.out = self.out[0] if carried else self.beyond(0, held), self.beyond(1, goal)
        self.away = self.off(1, goal)
        self.goals = deque([self.away] * FRAMES, maxlen=FRAMES)
        self.note(step, "open", text=text, carried=carried, out=list(self.out))
        if carried:
            self.lifted = step if self.lifted is None else self.lifted
            self.turn(state, step)
        else:
            self.low = float(held[2])
            self.o = self.aim = self.off(0, held)
            self.seen, self.door = held[:2].copy(), True
            self.marks = deque([(self.S, self.o)] * FRAMES, maxlen=FRAMES)

    def turn(self, state, step):
        """要凑到的换成目的地的（刚量过），照它看门。"""
        held, goal = self.thing(state), self.goal(state)
        self.aim, self.seen, self.door = self.away, goal[:2].copy(), True
        if self.over is not None or np.linalg.norm(held - goal) < self.r.next:
            self.shut(GOAL, step, "一开始就近")

    # ---------------- 发命令以前 ----------------
    def push(self, raw, step):
        """策略发的一步 → 改过的七维；不用加就是 None，原样发。"""
        self.u = self.a = np.zeros(2)
        if self.row is None:
            return None
        if self.lifted is not None and self.over is None and raw[6] < 0:
            self.over = step
            self.note(step, "over")
        owe = self.aim - self.B
        if self.over is not None or size(owe) <= self.r.done:
            return None
        u = owe / self.r.unit
        n = size(u)
        if n > self.r.push:
            u = u * (self.r.push / n)
        base = np.clip(raw[:2].astype(np.float64), -1, 1)
        out = np.clip(base + u, -1, 1)
        self.u, self.a = u, out - base
        return np.concatenate([out, raw[2:].astype(np.float64)])

    def rest(self):
        """不是策略发的一步：不加；手会被拉回锁住的地方，没走完的不会再走。"""
        self.u = self.a = np.zeros(2)
        self.B, self.w = self.S, np.zeros(2)

    # ---------------- 走完一步 ----------------
    def settle(self, state, step, grip, mine):
        """grip：这一步策略发的爪子命令，不是策略发的是 None。mine：发这一步的时候，账是不是当前这句的。"""
        was, d = self.lifted, self.r.unit * self.a
        self.B = self.B + d
        self.w = self.r.keep * self.w + self.r.get * d
        self.S = self.S + self.w
        self.live = self.row is not None and mine
        if grip is not None:
            self.grip, self.closed = grip, self.closed or grip > 0
        if self.live:
            if was is not None:
                self.o = self.o + self.w
            elif grip is not None and self.up(state):
                self.lifted = step
                self.away = self.off(1, self.goal(state))
                self.note(step, "lift")
        self.marks.append((self.S, self.o))
        learnt = self.live and self.watch(state, step, was)
        self.goals.append(self.away)
        self.new, self.mended = 2 * self.mended + learnt, False

    def up(self, state):
        q = state["gripper_qpos"]
        return self.grip > 0 and float(self.thing(state)[2]) - self.low > self.r.lift and q[0] - q[1] >= self.r.grip

    def watch(self, state, step, was):
        """看门、认 → 认了没有。"""
        held, goal = self.thing(state), self.goal(state)
        if self.lifted is None:                                     # 去抓
            if self.door and (self.grip > 0 or np.linalg.norm(state["eef_pos"] - held) < self.r.near):
                self.shut(THING, step, "合过爪" if self.grip > 0 else "近了")
            if self.door and not self.out[0] and size(held[:2] - self.seen) > self.r.dead:
                self.take(held, step)
                self.marks[-1] = (self.S, self.o)                   # 只换刚记进去的这一帧
                return True
        elif was is None:                                           # 就是这一步拿起来的，目的地刚量过
            self.turn(state, step)
            self.goals = deque([self.away] * FRAMES, maxlen=FRAMES)
        else:                                                       # 拿着走
            if self.door and (self.over is not None or np.linalg.norm(held - goal) < self.r.next):
                self.shut(GOAL, step, "张爪" if self.over is not None else "近了")
            if self.door and not self.out[1] and size(goal[:2] - self.seen) > self.r.dead:
                self.put(goal, step)
                return True
        return False

    def shut(self, which, step, why):
        self.door = False
        self.note(step, "shut", which=which, why=why)

    def take(self, held, step, late=False):
        self.o = self.aim = self.off(0, held)
        self.seen = held[:2].copy()
        self.note(step, "learn", which=THING, off=self.o.tolist(), late=late)

    def put(self, goal, step, late=False):
        self.away = self.aim = self.off(1, goal)
        self.seen = goal[:2].copy()
        self.note(step, "learn", which=GOAL, off=self.away.tolist(), late=late)

    # ---------------- 继续的那一刻 ----------------
    def resume(self, state, at, step):
        """at：停下那一刻的状态。剩下的动作已经清掉，还没有重新叫策略。"""
        if self.row is None:
            return
        moved = lambda f: size(f(state)[:2] - self.seen) > self.r.dead and size(f(state)[:2] - f(at)[:2]) > self.r.dead
        if self.lifted is None and not self.closed and not self.out[0] and moved(self.thing):
            self.take(self.thing(state), step, late=True)
            self.marks, self.mended = deque([(s, self.o) for s, _ in self.marks], maxlen=FRAMES), True
        elif self.lifted is not None and self.over is None and not self.out[1] and moved(self.goal):
            self.put(self.goal(state), step, late=True)
            self.goals, self.mended = deque([self.away] * FRAMES, maxlen=FRAMES), True

    # ---------------- 喂 ----------------
    def dress(self, frames):
        """真的几帧 → 喂给策略的几帧。"""
        (key, rows), out = self.row.goal, []
        for f, (s, o), d in zip(frames, self.marks, self.goals):
            g = {k: np.array(v) for k, v in f.items()}
            g["eef_pos"][:2] -= s
            g["obj_pos"][self.row.thing, :2] -= o
            g[key][list(rows), :2] -= d
            out.append(g)
        return out


class Follow(Pausable):
    def __init__(self, inner, *, table, rates, **kw):
        super().__init__(inner, **kw)
        if self.core.obs_transform is not None:
            raise ValueError("中间层另有观测变换：没有核过两样一起用")
        if self.max_pos != rates.reach:
            raise ValueError(f"命令 ±1 是 {self.max_pos} 米，不是 {rates.reach}：账是照那只手量的")
        if self.core.cfg.n_obs_steps != FRAMES:
            raise ValueError(f"历史是 {self.core.cfg.n_obs_steps} 帧，不是 {FRAMES} 帧")
        self.table, self.book = dict(table), Ledger(rates)
        self.plain, self.core.policy_obs = self.core.policy_obs, self.view

    def reset(self, state, seed):
        super().reset(state, seed)
        self.book.clear()
        self.by_policy = self.mine = False                          # 这一步是不是策略发的；账是不是当前这句的
        self.jaw = 0.0                                              # 这一步实际发的爪子命令

    def set_instruction(self, text, mode="new"):
        if mode != "new":
            raise ValueError(f"只核过以 new 下达，收到 {mode}")
        super().set_instruction(text, mode=mode)

    def view(self):
        """这一次采样喂给策略的（未加 batch 维）。每句第一次叫策略的时候开账。"""
        c = self.core
        if c.instr_step == 0:
            self.book.open(self.table.get(c.instruction), c.instruction, c.state, bool(getattr(c, "held", False)), c.step)
        if self.book.row is None:
            return self.plain()
        return token_obs(build_obs(stack_states(self.book.dress(c.hist.frames))), c.instr_vec, c.name_emb, c.cfg)

    def act(self):
        cmd = super().act()
        self.by_policy = isinstance(cmd, PolicyAction)
        self.mine = self.by_policy or self.core.instr_step > 0      # 新的一句已经下达、还没叫过策略的：账还是旧的
        if not self.by_policy:
            self.book.rest()
            return cmd
        out = self.book.push(np.array(cmd.vec), self.step + 1)
        return cmd if out is None else PolicyAction(out)

    def sent(self, cmd):
        super().sent(cmd)
        self.jaw = float(cmd[-1])

    def observe(self, state):
        ev = super().observe(state)
        self.book.settle(state, self.step, self.jaw if self.by_policy else None, self.mine)
        return ev

    def _go(self, doing, switched, voided):
        at, same = self.at, switched is None and self.ex.where()["phase"] == ACT and self.core.instr_step > 0
        super()._go(doing, switched, voided)
        if same:
            self.book.resume(self.core.state, at, self.step)


if __name__ == "__main__":
    from cerebel.evaluation import inflow_synth
    inflow_synth.main()
