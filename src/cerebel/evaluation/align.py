"""对准（J）的接线：Pausable 的实验用子类，摆场景的外壳，和一层只记东西的策略外壳（设计见 docs/gen2/align.md 第 3、4 节和登记）。runtime/ 和现在的入口、流程都不动，没有别的地方用它。场景由调用方给，本模块不载入 LIBERO。

    r, full = run(scene, kit, task, text, goals, init, fixtures, log)      # 走一条基本指令；三种做法用同一个类

Align   只收：要抓的是哪样、目的地是哪样（设施连同它的标记点）、两个老地方、用哪种做法。不收挪动向量，也不收场景挪没挪
  now    现在：不停，喂真的，逐位走原来那条路
  stop   只停：停两次，锁在原处，喂真的
  align  对准：停两次，把锁住的位置横着移过去；喂给模型的，手、要抓的减去已经挪了多少，目的地减去它自己的偏差，别的照真的
  第一次停  reset 以后马上喊，第一步动作以前就停住了；对着要抓的
  第二次停  拿起来（上一条爪子命令是合，比起始高 LIFT 以上）以后，升到 HIGH，或者满 WAIT 步，就算可以挪；等里面的队列空了，还拿着才停；对着目的地，它的偏差这时再量一次。
            不拿着，或者中间掉回 LIFT_MIN 以下，当没拿起来，重新等。整局只一次
  停多久    LEAST～MOST 步；离目标不到 NEAR，而且这一步手走了不到 SLOW，就继续
  记账      真的继续的那一刻，实测的手 − 停的那一刻实测的手，加进"已经挪了多少"。命令写多少不算数：手一步只走一部分
  真的历史、状态、随机流一个数都不改。每次挪手记一行在 moves 里
Placed  包在场景外面，只管 reset：能动的东西各平移一次（没挪的平移 0），一起落稳 SETTLE 步。挪的那样照 choose_displacement 的规矩查，不过就从 reset 重新来，换下一个方向；都不过，报 NoPlace
Tap     包在策略外面：每次真正交给 predict_action 的五样各记一个摘要，手、四样东西、标记点的位置存完整的；这时真的历史也记一个摘要（hist），拼完五样以后它应当一个数都没变
"""
from dataclasses import replace
from functools import partial

import numpy as np

from cerebel.evaluation import align_design as ad
from cerebel.evaluation.align_design import ALIGN, CHUNK, GRIP_MIN, HIGH, LEAST, LIFT, LIFT_MIN, MOST, NEAR, NOW, SLOW, THING, WAIT
from cerebel.evaluation.feel import FED, frame
from cerebel.evaluation.redirect import FRAME_KEYS, digest
from cerebel.evaluation.stopgo import run_basic
from cerebel.obs.libero_goal import build_obs, stack_states, token_obs
from cerebel.runtime.pause import PAUSED, RUN, Pausable

GOAL = ad.GOAL


class Align(Pausable):
    def __init__(self, inner, *, way=NOW, thing=0, goal=("obj_pos", (3,)), old=((0.0, 0.0), (0.0, 0.0)), **kw):
        """thing：要抓的在 obj_pos 里第几行。goal：(在哪一项里, 哪几行)，第一行是参考点，别的一起减。old：两个老地方 (x, y)，米。"""
        super().__init__(inner, least=LEAST, **kw)
        if way not in ad.WAYS:
            raise ValueError(f"没有这种做法：{way}")
        if self.core.obs_transform is not None:
            raise ValueError("中间层另有观测变换：没有核过两样一起用")
        self.way, self.thing, self.goal, self.old = way, thing, (goal[0], list(goal[1])), dict(zip((THING, GOAL), map(np.array, old)))
        self.real, self.core.policy_obs = self.core.policy_obs, self.look

    def reset(self, state, seed):
        super().reset(state, seed)
        self.z0, self.grip = float(state["obj_pos"][self.thing][2]), 0.0      # 起始高度；上一条策略发的爪子命令
        self.shift = np.zeros(2)                                    # 手已经挪了多少，量出来的
        self.off = {w: self.measure(w, state) for w in (THING, GOAL)}
        self.lift, self.ready = None, False                         # 拿起来的那一步；可以挪了没有
        self.moves, self.left = [], [] if self.way == NOW else [THING, GOAL]      # 每次挪手一行；还没挪的
        if self.left:
            self.pause()

    # ---------------- 量、记账、喂 ----------------
    def measure(self, which, state):
        """偏差 = 现在的水平位置 − 老地方。"""
        key, rows = ("obj_pos", [self.thing]) if which == THING else self.goal
        return state[key][rows[0], :2] - self.old[which]

    def account(self, want, got):
        """想挪多少，实际挪了多少 → 记多少。"""
        return got

    def dress(self, f):
        """真的一帧 → 喂给模型的一帧。"""
        g, (key, rows) = frame(f), self.goal
        g["eef_pos"][:2] -= self.shift
        g["obj_pos"][self.thing, :2] -= self.shift
        g[key][rows, :2] -= self.off[GOAL]
        return g

    def look(self):
        """这一次采样喂给模型的（未加 batch 维）。"""
        if self.way != ALIGN:
            return self.real()
        return token_obs(build_obs(stack_states([self.dress(f) for f in self.core.hist.frames])), self.core.instr_vec, self.core.name_emb, self.core.cfg)

    # ---------------- 停、继续 ----------------
    def sent(self, cmd):
        super().sent(cmd)
        if not self.own:
            self.grip = float(cmd[-1])

    def _pause(self, voided):
        new = self.mode != PAUSED
        super()._pause(voided)
        if not new:
            return
        which, (p, q), want = self.left[0], self.pose, np.zeros(2)
        if which == GOAL:
            self.off[GOAL] = self.measure(GOAL, self.core.state)
        if self.way == ALIGN:
            want = self.off[which] - self.shift
            self.pose = np.r_[p[:2] + want, p[2]], q
        self.last, self.near = p.copy(), False
        self.moves.append({"which": which, "step": self.step, "lift": self.lift, "queue": len(self.core.queue), "before": p.tolist(), "want": want.tolist(), "held": None, "after": None, "got": None, "near": None})

    def _unpause(self):
        held, row = self.held, self.moves[-1]
        super()._unpause()
        if self.mode != RUN:
            raise RuntimeError("停了以后没有继续成")
        p = self.core.state["eef_pos"]
        got = p[:2] - np.array(row["before"])[:2]
        row.update(held=held, after=p.tolist(), got=got.tolist(), near=self.near)
        if self.way == ALIGN:
            self.shift = self.shift + self.account(np.array(row["want"]), got)
        self.left.pop(0)

    # ---------------- 每一步 ----------------
    def observe(self, state):
        ev = super().observe(state)
        if ev is not None and ev.kind in ("done", "timeout"):       # 回合就在这一步结束：不停了
            return ev
        if self.mode == PAUSED:
            self.settle(state)
        elif self.left == [GOAL]:
            self.watch_lift(state)
        return ev

    def settle(self, state):
        """停着：到位了没有，该不该继续。"""
        p = state["eef_pos"]
        self.near = bool(np.linalg.norm(p[:2] - self.pose[0][:2]) < NEAR and np.linalg.norm(p - self.last) < SLOW)
        self.last = p.copy()
        if self.held >= MOST or self.held >= self.least and self.near:
            self.unpause()

    def watch_lift(self, state):
        """第一次挪过了：等拿起来，等这一口做完，还拿着就停第二次。"""
        up, q = float(state["obj_pos"][self.thing][2]) - self.z0, state["gripper_qpos"]
        if self.lift is None:
            if not (self.grip > 0 and up > LIFT):
                return
            self.lift, self.ready = self.step, False
        elif up <= LIFT_MIN:
            self.lift = None
            return
        self.ready = self.ready or up >= HIGH or self.step - self.lift >= WAIT
        if not self.ready or self.core.queue:
            return
        if self.grip > 0 and up > LIFT_MIN and q[0] - q[1] >= GRIP_MIN:
            self.pause()
        else:
            self.lift = None


class NoPlace(Exception):
    """几个方向都挪不成。told：每个方向为什么不行。"""

    def __init__(self, told):
        super().__init__("几个方向都挪不成")
        self.told = told


class Placed:
    """things：能动的，照次序平移。moved：挪哪样，None = 都平移 0。angles：候选方向。goal：这条指令的谓词。"""

    def __init__(self, scene, things, moved=None, angles=(), goal=None):
        self.scene, self.things, self.moved, self.angles, self.goal, self.told = scene, things, moved, angles, goal, None

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def reset(self, init=None, seed=None, fixtures=None):
        self.told = {"moved": self.moved, "offset": None, "tries": [], "before": None, "beside": None}
        for th in self.angles if self.moved else (None,):
            off = np.zeros(3) if th is None else ad.SHIFT * np.array([np.cos(th), np.sin(th), 0.0])
            state = self.scene.reset(init, seed=seed, fixtures=fixtures)
            ph, before = self.scene.physics, np.array(state["obj_pos"])
            for o in self.things:
                ph.translate_object(o, off if o == self.moved else np.zeros(3))
            why = None if th is None else self.wrong(ph, "平移以后")
            if why is None:
                state = self.scene.hold(ad.SETTLE)
                why = None if th is None else self.wrong(ph, "落稳以后", state, before)
            if th is not None:
                self.told["tries"].append({"angle": th, "why": why})
            if why is None:
                self.told.update(offset=off[:2].tolist(), before=before.tolist(), beside={o: sorted(ph.contacts_of(o) - {"table"}) for o in self.things})
                return state
        raise NoPlace(self.told)

    def wrong(self, ph, when, state=None, before=None):
        """照 choose_displacement 的规矩查被挪的那样；没问题 → None。"""
        c = ph.contacts_of(self.moved)
        if c != {"table"}:
            return f"{when}碰着 {'、'.join(sorted(c - {'table'})) or '不到桌子'}"
        if state is None:
            return None
        i = self.scene.state_spec.objects.index(self.moved)
        if abs(float(state["obj_pos"][i][2] - before[i][2])) >= ad.Z_TOL:
            return "高度变了"
        return "指令已经成立" if self.scene.check(self.goal) else None


class Tap:
    """包在策略外面，别的都不变。"""

    def __init__(self, policy):
        self.policy, self.mid, self.rows, self.full = policy, None, [], []

    def predict_action(self, obs, generator=None):
        fed = {k: v[0].detach().cpu().numpy().copy() for k, v in obs.items()}
        out = self.policy.predict_action(obs, generator=generator)
        self.rows.append({"step": self.mid.core.step + 1, "hist": digest(*(f[k] for f in self.mid.core.hist.frames for k in FRAME_KEYS)), **{k: digest(fed[k]) for k in FED}})
        self.full.append((fed["proprio"], fed["objects"][..., :3].copy(), fed["sites"][..., :3].copy()))
        return out

    def arrays(self):
        return {k: np.stack(v) for k, v in zip(("fed_hand", "fed_things", "fed_sites"), zip(*self.full))}


def rows_of(k, spec):
    """这条指令的两样，在状态里是哪一项、哪几行 → 给 Align 的参数。"""
    j = ad.JOBS[k]
    return {"thing": spec.objects.index(j.thing), "goal": ("site_pos", tuple(map(spec.sites.index, j.sites))) if j.sites else ("obj_pos", (spec.objects.index(j.goal),)), "old": j.old}


def place(scene, task, goal):
    """照清单里的一项，把场景包好。"""
    k, a = task["instr"], task["layout"]
    return Placed(scene, ad.loose(k), ad.moved(k, a), [] if a == ad.HERE else ad.angles(k, a, task["episode"]), goal)


def run(scene, kit, task, text, goals, init, fixtures=None, log=None, cls=Align):
    """→ (可以写进 JSON 的结果, 每次采样喂的手、四样东西、标记点)。结果是 run_basic 的，另加 feeds（五样的摘要）和 moves（每次挪手一行）。旧的 A 没有 way：照"现在"走。"""
    tap = Tap(kit.policy)

    def wrap(inner, **kw):
        tap.mid = partial(cls, way=task.get("way", NOW), **rows_of(task["instr"], scene.state_spec))(inner, **kw)
        return tap.mid
    r = run_basic(scene, replace(kit, policy=tap), task, text, goals, init, fixtures, log, wrap)
    return dict(r, feeds=tap.rows, moves=tap.mid.moves), tap.arrays()


if __name__ == "__main__":
    assert CHUNK == 8
    from cerebel.evaluation import align_synth
    align_synth.main()
