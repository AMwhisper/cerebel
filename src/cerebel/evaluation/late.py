"""看得晚、看得抖（Q）的接线：半路又挪（P）的 Follow 外面只加一个口子，每一步环境给的状态先换成“看到的”，再交给它（设计见 docs/gen2/late.md 第 3 节和登记）。runtime/、P、N、J 和别的旧文件、现在的入口和流程都不动，没有别的地方用它。场景由调用方给，本模块不载入 LIBERO。

    r, full = run(scene, kit, task, text, goals, init, fixtures, log)      # 走一条基本指令；task 里的 late、sigma、push 说晚几步、每个方向抖几米、推不推

Late   P 的 Follow 的子类，另外只收四样：lag 晚几步，sigma 抖几米，table 抖的表 [第几份报告, 七样, 三个方向]，push 推不推。不收滑动向量、第几步滑，也不收真的状态以外的任何记号
  看到的    四样东西、七个标记点、四个关节是 lag 步以前的（开局以前一直是开局那一刻的）；四样东西、三件设施的位置每个方向再加 sigma × 这一份报告抽的抖，同一件设施的标记点加同一个。手、爪子是现在的真的
            每来一份报告只换一次，历史里存着的照当时的样子留着。抖是 0 就不加，晚是 0 就不换旧帧
            中间层的 reset、observe 收的都是它，别的口子没有。量偏差、看门、认、换目标、喂模型，用的都是这一份
  拿着      只看手自己：这一步实发的爪子命令是合，两指隔着 HOLD_GAP 以上，而且早就算拿着，或者这一步两指的距离变了不到 HOLD_STILL
  随手推    push 开着、lag > 0、拿着，三样都有才推：lag 步以前要抓的在手里的什么地方，就当现在还在那儿，朝向跟着手一起转。只换喂给模型的那一份，先推，再照 P 减账；账、门、认、换目标都不用它。历史里两帧各用自己那一步推的
Watch  包在场景最外面，只记东西：每一步走完，照真的场景另读一次这条指令成立没有，核对的时候和中间层那边判的比
判成没成、碰没碰倒、东西什么时候滑，都在外面照真的，Late 看不到。
"""
from collections import deque
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.evaluation import again as ag
from cerebel.evaluation.feel import frame
from cerebel.evaluation.late_design import HOLD_GAP, HOLD_STILL, NOISE_SEED, REPORTS, SEVEN, SITE_OF
from cerebel.evaluation.redirect import FRAME_KEYS, digest

LAGGED = ("obj_pos", "obj_quat", "site_pos", "fixture_qpos")        # 靠快感知看的；别的三项是手自己的
place, vector = ag.place, ag.vector


def noise(k, e):
    """这个编号的抖，标准正态；各支同一张。"""
    return np.random.default_rng([NOISE_SEED, k, e]).standard_normal((REPORTS, SEVEN, 3))


def width(state):
    """两指的距离。"""
    return float(state["gripper_qpos"][0] - state["gripper_qpos"][1])


class Late(ag.Follow):
    def __init__(self, inner, *, lag, sigma, table, push, **kw):
        super().__init__(inner, **kw)
        self.lag, self.sigma, self.table, self.push = lag, sigma, table, push

    # ---------------- 换成看到的 ----------------
    def see(self, state):
        """真的 → 看到的，第 self.count 份报告。"""
        self.tape.append({k: np.array(state[k]) for k in LAGGED})
        out = {k: np.array(v) for k, v in state.items()} | {k: v.copy() for k, v in self.tape[0].items()}
        if self.sigma:
            e = self.sigma * self.table[self.count]
            out["obj_pos"] = out["obj_pos"] + e[:4]
            out["site_pos"] = out["site_pos"] + e[list(SITE_OF)]
        return out

    def note(self):
        """留底：最里面真正收到的那一份，不是上面换好的那一份。"""
        got = self.core.state
        self.given.append((got["obj_pos"].copy(), got["site_pos"].copy(), [digest(got[k]) for k in FRAME_KEYS]))

    def reset(self, state, seed):
        self.count, self.tape = 0, deque([{k: np.array(state[k]) for k in LAGGED}] * (self.lag + 1), maxlen=self.lag + 1)
        self.given, self.carried, self.mixed, self.holding, self.gap = [], [], [], False, width(state)
        seen = self.see(state)
        super().reset(seen, seed)
        self.note()
        self.hands = deque([(seen["eef_pos"], seen["eef_quat"])] * (self.lag + 1), maxlen=self.lag + 1)      # 每份报告里的手，往回 lag 步
        self.ahead = deque([self.carry(seen)] * 2, maxlen=2)        # 历史里那两帧，要抓的各喂成什么、推了没有
        self.carried.append((self.holding, *self.ahead[-1][:2]))

    def observe(self, state):
        self.count += 1
        seen, g = self.see(state), width(state)
        self.holding = self.grip > 0 and g >= HOLD_GAP and (self.holding or abs(g - self.gap) < HOLD_STILL)
        self.gap = g
        ev = super().observe(seen)
        self.note()
        self.hands.append((seen["eef_pos"], seen["eef_quat"]))
        self.ahead.append(self.carry(seen))
        self.carried.append((self.holding, *self.ahead[-1][:2]))
        return ev

    # ---------------- 随手推 ----------------
    def carry(self, seen):
        """要抓的那样，这一步该喂成什么 → (位置, 朝向, 推了没有)。没推的就是看到的。"""
        x, q = seen["obj_pos"][self.thing], seen["obj_quat"][self.thing]
        if not (self.push and self.lag > 0 and self.holding):
            return x, q, False
        (p0, q0), (p1, q1) = self.hands[0], self.hands[-1]          # 那时的手，现在的手
        turn = Rotation.from_quat(q1) * Rotation.from_quat(q0).inv()
        return p1 + turn.apply(x - p0), (turn * Rotation.from_quat(q)).as_quat(), True

    def look(self):
        """这一次采样喂给模型的（未加 batch 维）。推的，先把两帧里要抓的换掉，再走 P 原来那条路减账。"""
        out = plain = super().look()
        if not self.push:
            return out
        on = [a[2] for a in self.ahead]
        if any(on):
            hist = self.core.hist
            self.core.hist = SimpleNamespace(frames=[self.swapped(f, a) for f, a in zip(hist.frames, self.ahead)])
            try:
                out = super().look()
            finally:
                self.core.hist = hist
            self.used.pop()                                         # 同一次采样，减数只记一遍
        self.mixed.append((*on, any(plain[k].numpy().tobytes() != out[k].numpy().tobytes() for k in plain)))
        return out

    def swapped(self, f, ahead):
        x, q, on = ahead
        if not on:
            return f
        g = frame(f)
        g["obj_pos"][self.thing], g["obj_quat"][self.thing] = x, q
        return g

    # ---------------- 记 ----------------
    def arrays(self):
        """late_things、late_sites：每份报告里的位置；late_given：最里面真正收到的七项各一个摘要，次序照 FRAME_KEYS。推的另有：拿着没有，喂成什么，每次采样两帧各推了没有、喂的真的变了没有。"""
        things, sites, given = zip(*self.given)
        out = super().arrays() | {"late_things": np.array(things), "late_sites": np.array(sites), "late_given": np.array(given)}
        if self.push:
            held, pos, quat = zip(*self.carried)
            out |= {"late_hold": np.array(held, bool), "late_fwd_pos": np.array(pos), "late_fwd_quat": np.array(quat), "late_used": np.array(self.mixed, bool)}
        return out


class Watch:
    def __init__(self, scene, goal):
        self.scene_, self.late_goal, self.late_won = scene, goal, []

    def __getattr__(self, name):
        return getattr(self.scene_, name)

    def step(self, cmd):
        state = self.scene_.step(cmd)
        self.late_won.append(bool(self.scene_.check(self.late_goal)))
        return state


def run(scene, kit, task, text, goals, init, fixtures=None, log=None, cls=Late):
    """→ (可以写进 JSON 的结果, 逐步、逐次采样的数组)。P 记的那几列照样记，写法、次序不变，state_ 开头的仍旧是真的；另加 late_ 开头的几列（late_won 是照真的场景另读的成立没有），meta 里另加抖的表的摘要（noise）和看到的拿起来在第几步（sensed）。scene 是 place 包好的。"""
    table, made, watch = noise(task["instr"], task["episode"]), [], Watch(scene, goals[task["instr"]])

    def make(inner, **kw):
        made.append(cls(inner, lag=task["late"], sigma=task["sigma"], table=table, push=task["push"], **kw))
        return made[-1]
    r, full = ag.run(watch, kit, task, text, goals, init, fixtures, log, cls=make)
    return dict(r, noise=digest(table), sensed=made[0].changed), full | {"late_won": np.array(watch.late_won)}


if __name__ == "__main__":
    from cerebel.evaluation import late_synth
    late_synth.main()
