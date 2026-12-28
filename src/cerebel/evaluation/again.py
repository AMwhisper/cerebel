"""半路又挪（P）的接线：边走边对（N）的 Walk 上加一层，每一步重新量；和场景外面一层，半路把一样东西滑开（设计见 docs/gen2/again.md 第 3 节和登记）。runtime/、N、J 和别的旧文件、现在的入口和流程都不动，没有别的地方用它。场景由调用方给，本模块不载入 LIBERO。

    r, full = run(scene, kit, task, text, goals, init, fixtures, log)      # 走一条基本指令；task["way"] 是 again 就用 Follow，是 walk 就用 N 的 Walk 原样，都开着

Follow  更新的那一支。N 的每一步怎么算、怎么喂不改，账先记完、换不换先看完，再做这几件事。开关、收什么都照 Walk，另外一样都不收：不收挪动向量、第几步滑，也不收场景滑没滑
  认的      上次认的位置：开始时是要抓的，换目标的那一刻起是目的地
  门        去抓：上一条爪子命令是合，或者手离要抓的不到 NEAR，就关上；换的那一步换成另一道门，拿着的离目的地不到 NEXT，或者已经永久不加，就关上。关了不再开。长度是三维的，都看刚体原点（设施看标记点）
  认        门开着，而且水平离认的超过 DEAD → 认现在的位置，重新算偏差，要凑到的换成它；B、w、S 都不动
  喂给模型  手、要抓的照 Walk，要抓的那份减数从认的那一帧起换新的；目的地每一帧减自己那时有效的，换的那一刻两帧都换成新量的
Slide   包在 J 的 Placed 外面、N 的 Door 里面。约定的那一步起连着 PIECES 步，每一步先把那样东西平移一段，再执行命令。去抓的执行过一次合、拿着走的换过以后执行过一次张，从下一步起永远不滑
        拿起来（换目标）是第几步，它自己从状态和执行过的爪子命令认，和 Walk 同一条规矩，核对的时候两边要一样
        每次平移的前后各记一份整个仿真状态；每一步另记控制器取目标时用的那个点真的在哪：站在 sim.step 门口，在这一步第一个小拍以前读，不另外 forward
"""
import json
from collections import deque
from dataclasses import replace

import numpy as np

from cerebel.evaluation import align as al
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import walk as wk
from cerebel.evaluation.again_design import AGAIN, DEAD, NEAR, NEXT, PIECES
from cerebel.evaluation.align_design import GOAL, THING
from cerebel.evaluation.feel import frame
from cerebel.evaluation.stopgo import run_basic
from cerebel.obs.libero_goal import build_obs, stack_states, token_obs

COLUMNS = ("open", "new", "seen", "aim", "goal")                    # 每步走完以后：门开着没有，这一步认了没有，认的在哪，要凑到的，这一帧的目的地减数
SHUT, CLOSE, OPENED, AT_ONCE = "合过爪", "近了", "张爪", "一拿起来就近"      # 门为什么关


class Follow(wk.Walk):
    def reset(self, state, seed):
        super().reset(state, seed)
        self.seen, self.door = state["obj_pos"][self.thing, :2].copy(), True
        self.goals = deque([self.away[-1]] * 2, maxlen=2)           # 历史里那两帧各自的目的地减数
        self.shut, self.news, self.track, self.used = [], [], [], []

    def there(self, state):
        """目的地的参考点。"""
        key, rows = self.goal
        return state[key][rows[0]]

    def close(self, which, why):
        self.door = False
        self.shut.append([which, self.step, why])

    def learn(self, which, at, off):
        self.seen, self.aim = at[:2].copy(), off
        self.news.append([which, self.step, off.tolist()])

    # ---------------- 走完一步 ----------------
    def observe(self, state):
        was, many = self.changed, len(self.news)
        ev = super().observe(state)
        if self.on:
            self.follow(state, was)
        self.goals.append(self.away[-1])
        self.track.append((self.door, len(self.news) > many, self.seen, self.aim, self.away[-1]))
        return ev

    def follow(self, state, was):
        held, goal = state["obj_pos"][self.thing], self.there(state)
        if self.changed is None:                                    # 去抓
            if self.door and (self.grip > 0 or np.linalg.norm(state["eef_pos"] - held) < NEAR):
                self.close(THING, SHUT if self.grip > 0 else CLOSE)
            if self.door and np.hypot(held[0] - self.seen[0], held[1] - self.seen[1]) > DEAD:
                self.o = self.off_thing(state)
                self.learn(THING, held, self.o)
                self.marks[-1] = (self.S, self.o)
        elif was is None:                                           # 就是这一步换的：Walk 刚量过目的地，不再另量
            self.seen, self.door = goal[:2].copy(), True
            if self.over is not None or np.linalg.norm(held - goal) < NEXT:
                self.close(GOAL, AT_ONCE)
            self.goals = deque([self.away[-1]], maxlen=2)           # 前一帧也换成新的
        else:                                                       # 拿着走
            if self.door and (self.over is not None or np.linalg.norm(held - goal) < NEXT):
                self.close(GOAL, OPENED if self.over is not None else CLOSE)
            if self.door and np.hypot(goal[0] - self.seen[0], goal[1] - self.seen[1]) > DEAD:
                self.away.append(self.off_goal(state))
                self.learn(GOAL, goal, self.away[-1])

    # ---------------- 喂 ----------------
    def look(self):
        """这一次采样喂给模型的（未加 batch 维）。"""
        if not self.on:
            return self.real()
        (key, rows), out = self.goal, []
        for f, (s, o), d in zip(self.core.hist.frames, self.marks, self.goals):
            g = frame(f)
            g["eef_pos"][:2] -= s
            g["obj_pos"][self.thing, :2] -= o
            g[key][rows, :2] -= d
            out.append(g)
        self.used.append(np.array(self.goals))
        return token_obs(build_obs(stack_states(out)), self.core.instr_vec, self.core.name_emb, self.core.cfg)

    # ---------------- 记 ----------------
    def arrays(self):
        return super().arrays() | {f"again_{k}": np.array(v) for k, v in zip(COLUMNS, zip(*self.track))} | {"again_used": np.array(self.used)}

    def heard(self):
        """门第几步关、为什么关；认了几次、认成多少。"""
        return {"shut": self.shut, "news": self.news}


class Slide:
    """what：滑要抓的还是目的地，None = 不滑。name：那样东西。after：第几步以后起滑。vector：整段 (x, y)，米。thing：要抓的在 obj_pos 里第几行。自己的东西都带 slide_ 开头，不挡住里面场景的。"""

    def __init__(self, scene, thing, what=None, name=None, after=None, vector=None):
        self.scene, self.slide_thing, self.slide_what, self.slide_name, self.slide_after = scene, thing, what, name, after
        self.slide_piece = None if what is None else np.array([vector[0], vector[1], 0.0]) / PIECES

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def reset(self, init=None, seed=None, fixtures=None):
        state = self.scene.reset(init, seed=seed, fixtures=fixtures)
        self.slide_n, self.slide_low = 0, float(state["obj_pos"][self.slide_thing][2])
        self.slide_lift = self.slide_shut = self.slide_let = None   # 拿起来、第一次执行合、拿起来以后第一次执行张，各在第几步
        self.slide_went, self.slide_rows, self.slide_hits, self.slide_points, self.slide_fresh = [], [], [], [], False
        self.slide_watch()
        return state

    def slide_watch(self):
        """站在 sim.step 门口：每一步第一个小拍以前，看控制器用的那个点。"""
        ph = self.scene.physics
        sim, one = ph.sim, ph.sim.step
        site = sim.model.site_name2id(ph.arm_controller().eef_name)

        def step(*a, **kw):
            if self.slide_fresh:
                self.slide_fresh = False
                self.slide_points.append(np.array(sim.data.site_xpos[site]))
            return one(*a, **kw)
        sim.step = step

    def slide_due(self, s):
        """第 s 步该不该滑：只看步数和已经执行过的爪子命令。"""
        if self.slide_what is None:
            return False
        start, stop = (self.slide_after, self.slide_shut) if self.slide_what == THING else (None if self.slide_lift is None else self.slide_lift + self.slide_after, self.slide_let)
        return start is not None and stop is None and start < s <= start + PIECES

    def slide_push(self, s):
        ph = self.scene.physics
        before = ph.flat_state()
        ph.translate_object(self.slide_name, self.slide_piece)
        self.slide_rows.append((s, before, ph.flat_state()))
        self.slide_hits.append(sorted(ph.contacts_of(self.slide_name) - {"table"}))

    def step(self, cmd):
        s = self.slide_n + 1
        self.slide_went.append(self.slide_due(s))
        if self.slide_went[-1]:
            self.slide_push(s)
        self.slide_fresh = True
        state = self.scene.step(cmd)
        self.slide_n, grip, q = s, float(cmd[6]), state["gripper_qpos"]
        if grip > 0 and self.slide_shut is None:
            self.slide_shut = s
        if grip < 0 and self.slide_lift is not None and self.slide_let is None:
            self.slide_let = s
        if self.slide_lift is None and grip > 0 and float(state["obj_pos"][self.slide_thing][2]) - self.slide_low > ad.LIFT and q[0] - q[1] >= ad.GRIP_MIN:
            self.slide_lift = s
        return state

    # ---------------- 记 ----------------
    def slide_why(self):
        """滑了几段就停了，为什么。"""
        if self.slide_what is None:
            return "不滑"
        if len(self.slide_rows) == PIECES:
            return "滑满了"
        if self.slide_what == GOAL and self.slide_lift is None:
            return "一直没拿起来"
        if (self.slide_shut if self.slide_what == THING else self.slide_let) is not None:
            return "合过爪了" if self.slide_what == THING else "张过爪了"
        return "回合结束了"

    def slide_arrays(self):
        n = len(self.slide_rows)
        flat = [np.array([r[i] for r in self.slide_rows], float) if n else np.zeros((0, len(self.scene.physics.flat_state()))) for i in (1, 2)]
        return {"slide_on": np.array(self.slide_went, bool), "slide_step": np.array([r[0] for r in self.slide_rows], np.int16), "slide_before": flat[0], "slide_after": flat[1], "again_point": np.array(self.slide_points)}

    def slide_told(self):
        return {"what": self.slide_what, "name": self.slide_name, "after": self.slide_after, "piece": None if self.slide_piece is None else self.slide_piece.tolist(), "lift": self.slide_lift, "pieces": len(self.slide_rows), "why": self.slide_why(), "hits": self.slide_hits}


def vector(path):
    """N 那一局登记的挪动向量（米），原样。"""
    with np.load(path) as z:
        return json.loads(str(z["meta"]))["placed"]["offset"]


def place(scene, task, goal, vec=None):
    """照清单里的一项把场景包好：原位照 N；要滑的，外面再包一层。"""
    k, a = task["instr"], task["slide"]
    return Slide(wk.place(scene, task, goal), scene.state_spec.objects.index(ad.JOBS[k].thing), a, a and ad.moved(k, a), task["after"], vec)


def run(scene, kit, task, text, goals, init, fixtures=None, log=None, cls=Follow):
    """→ (可以写进 JSON 的结果, 逐步、逐次采样的数组)。N 记的那几列照样记，写法、次序不变；另加 slid（滑的那一层）和 heard（门、认，更新才有）。scene 是 place 包好的。"""
    tap, door = wk.Tap(kit.policy), wk.Door(scene)

    def wrap(inner, **kw):
        tap.mid = (cls if task["way"] == AGAIN else wk.Walk)(inner, on=True, **al.rows_of(task["instr"], scene.state_spec), **kw)
        return tap.mid
    r = run_basic(door, replace(kit, policy=tap), task, text, goals, init, fixtures, log, wrap)
    full = {**tap.arrays(), **tap.mid.arrays(), "walk_sent": np.stack(door.sent), "walk_chunk": np.stack(tap.chunks), **scene.slide_arrays()}
    return dict(r, feeds=tap.rows, moves=[], walk=tap.mid.told(), calls=tap.calls, slid=scene.slide_told(), heard=tap.mid.heard() if task["way"] == AGAIN else None), full


if __name__ == "__main__":
    from cerebel.evaluation import again_synth
    again_synth.main()
