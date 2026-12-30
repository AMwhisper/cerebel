"""看一眼肘（T）的接线：把 runtime/glance.py 装进新入口，肘的余量包在场景外面，多记的几列（设计见 docs/gen2/elbow.md 和登记）。旧文件一个不改，没有别的地方用它。场景由调用方给，本模块不载入 LIBERO。

    log = ElbowLog(scene, kit.goals)
    r, full = flow(scene, kit, 教过的目录, task, init, log)      # 走一局；五支走同一份代码，只差 elbow_flow 里的数。scene 是这里的 place 包好的

剧本、开局怎么摆、每步记什么都照 S（evaluation/leave.py），另加：
Watched   环境给的那份状态，会数数：中间层读那两个数一次，记一次。记录那边读的不算
Seen      每次移位那一行多两样：why 往上那一段为什么走完，glance 那一眼
ElbowLog  两个数和别的状态一样逐行记（state_arm_slack、state_arm_slack_ok，T + 1 行）；每步多一列 elbow_reads，这一步中间层读了那两个数几次
"""
from dataclasses import asdict, replace

import numpy as np

from cerebel.envs.libero.slack import ArmSlack
from cerebel.evaluation import align as al
from cerebel.evaluation import elbow_design as ed
from cerebel.evaluation import inflow as nf
from cerebel.evaluation import leave as lv
from cerebel.evaluation import walk as wk
from cerebel.evaluation.elbow_flow import AWAY, LOOKS, READABLE, middle
from cerebel.evaluation.entry_rig import Waiting, assemble, drive
from cerebel.evaluation.follow_flow import rows
from cerebel.runtime.glance import GlanceMiddle

KEYS = ("arm_slack", "arm_slack_ok")


class Watched(dict):
    """book[0]：那两个数被读了几次。整份拿走的（values、items、照着键逐个取的复制）也算读了。"""

    def __init__(self, state, book):
        super().__init__(state)
        self.book = book

    def _read(self, n=1):
        self.book[0] += n

    def __getitem__(self, k):
        self._read(k in KEYS)
        return super().__getitem__(k)

    def get(self, k, other=None):
        self._read(k in KEYS)
        return super().get(k, other)

    def __iter__(self):                                             # 有了它，dict(state)、{**state} 会照着键逐个取，数得到
        return super().__iter__()

    def values(self):
        self._read(len(KEYS))
        return super().values()

    def items(self):
        self._read(len(KEYS))
        return super().items()

    def copy(self):
        return dict(self)

    def quietly(self):
        """记录用：原样一份，不算读了。"""
        return dict(dict.items(self))


class Counted:
    """包在场景外面，返回的状态换成 Watched。自己的东西带 counted_ 开头。"""

    def __init__(self, scene):
        self.counted_scene, self.counted_book = scene, [0]

    def __getattr__(self, name):
        if name.startswith("counted_"):
            raise AttributeError(name)
        return getattr(self.counted_scene, name)

    def reset(self, *args, **kw):
        self.counted_book[0] = 0
        return Watched(self.counted_scene.reset(*args, **kw), self.counted_book)

    def step(self, cmd):
        return Watched(self.counted_scene.step(cmd), self.counted_book)

    def state(self):
        return Watched(self.counted_scene.state(), self.counted_book)

    def hold(self, n):
        return Watched(self.counted_scene.hold(n), self.counted_book)


class Seen(GlanceMiddle, lv.Seen):
    """动作和 GlanceMiddle 一样。"""

    def _begin(self, text):
        n = len(self.moves)
        super()._begin(text)
        if len(self.moves) > n:
            self.moves[-1].update(why=None, glance=None)

    def observe(self, state):
        was = self.leave_stage
        ev = super().observe(state)
        if was is not None:
            r = self.repositioner
            self.moves[-1].update(why=r.why, glance=None if r.glance is None else dict(r.glance))
        return ev


class ElbowLog(lv.LeaveLog):
    def start(self, state):
        self.seen_reads = 0
        super().start(state)

    def _state(self, state):
        super()._state(state.quietly())

    def after_step(self, state, count):
        super().after_step(state, count)
        n = self.scene.counted_book[0]
        self._add(elbow_reads=np.int16(n - self.seen_reads))
        self.seen_reads = n


def place(scene, t, goal):
    """摆场景照 S；肘的余量紧贴真场景包，外面数读了几次。"""
    return nf.Glide(al.Placed(Counted(ArmSlack(scene, READABLE[t["way"]])), ed.LOOSE[t["instr"]], None, (), goal))


def flow(scene, kit, root, t, init, log):
    """→ (可以写进 JSON 的结果, 逐步、逐次采样的数组)。照 S 的 flow，只把中间层换成这一支的。"""
    tap = wk.Tap(kit.policy)
    eye = nf.Eye(tap, rows(scene.state_spec))
    state = scene.reset(init, seed=t["seed"])
    rig = assemble(replace(kit, policy=tap), scene, root, lambda s: scene.check(kit.goals[s]), middle=middle(t["way"], Seen), layer=Waiting)
    tap.mid, up = rig.mid, lv.Script(rig.words, ed.CELLS[t["cell"]], eye)
    log.open_eye(eye, state)
    scene.glide_eye, scene.glide_script = eye, up
    out = drive(rig, up, scene, state, t["seed"], log=log, on_step=up.press, max_steps=ed.MOST)
    more = {"f": rig.core.f, "z0": rig.core.z0, "told": nf.strip(up.told), "heard": nf.strip(up.heard), "limit": ed.MOST, "n_obs_steps": kit.cfg.n_obs_steps, "n_action_steps": kit.cfg.n_action_steps}
    mine = {"feeds": tap.rows, "calls": tap.calls, "lines": list(eye.lines.values()), "dropped": eye.lost, "diary": None, "slid": scene.glide_told(), "pressed": up.pressed, "picked_from": up.f, "ended": up.end}
    return dict(out, **more, **mine, moves=rig.core.moves, away=asdict(AWAY[t["way"]]), look={**asdict(LOOKS[t["way"]]), "readable": READABLE[t["way"]]}), {**nf.fed(tap), "follow_chunks": np.array(tap.chunks, np.float32).reshape(-1, nf.CHUNK, 7), **scene.glide_arrays()}


if __name__ == "__main__":
    from cerebel.evaluation import elbow_synth
    elbow_synth.main()
