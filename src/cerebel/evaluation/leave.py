"""放完先退开（S）的接线：把 runtime/leave.py 装进新入口，说话的剧本，多记的几列（设计见 docs/gen2/leave.md 和登记）。旧文件一个不改，没有别的地方用它。场景由调用方给，本模块不载入 LIBERO。

    log = LeaveLog(scene, kit.goals)
    r, full = flow(scene, kit, 教过的目录, task, init, log)      # 走一局；四支走同一份代码，只差 leave_flow.WAYS 里的数。scene 是这里的 place 包好的

走真正的装配和传话（entry_rig），外面套现在那层，R 关着。记法照 R（evaluation/inflow.py），另加：
Seen      只多记东西的中间层：每次移位一行（离开了没有、开始时的高和开口、两段各几步、升多少、水平偏多少）。松手、离开的步，旧的 phase 记 −1
LeaveLog  每步多记 leave_phase（0 不在，1 松手，2 离开）、leave_z0、leave_known（有没有 z0）、leave_past（走过了没有），都是这一步的命令已经算出来、还没执行时的；和走完以后三句话各自的谓词 leave_pred
Script    R 的剧本，只多一样：有一格报做完以后没人说话，过 80 步才说下一句
"""
from dataclasses import asdict, replace

import numpy as np

from cerebel.evaluation import align as al
from cerebel.evaluation import inflow as nf
from cerebel.evaluation import leave_design as ld
from cerebel.evaluation import walk as wk
from cerebel.evaluation.entry import Wide
from cerebel.evaluation.entry_rig import SAY, Waiting, assemble, drive
from cerebel.evaluation.follow_flow import rows
from cerebel.evaluation.leave_flow import WAYS, middle
from cerebel.runtime.leave import LET, RISE, LeaveMiddle

STAGE = {None: 0, LET: 1, RISE: 2}
PREDS = tuple(SAY[x] for x in (ld.DRAWER, ld.IN_DRAWER, ld.RACK))   # leave_pred 每一列是哪一句的谓词


class Seen(LeaveMiddle, Wide):
    """动作和 LeaveMiddle 一样。"""

    def reset(self, state, seed):
        super().reset(state, seed)
        self.moves, self.from_xy = [], None

    @property
    def leave_stage(self):
        """正在走新加的哪一段。"""
        return self.repositioner.stage if self.hold is None and self.repositioning else None

    def act(self):
        if self.leave_stage is not None:                            # 这几步 LeaveMiddle 自己出命令，不经过 Recorded
            self.now = {"stage": self.n, "hold": 0, "phase": -1, "instr": self.codes.index(self.text), "sampled": False, "lift": 0}
        return super().act()

    def _begin(self, text):
        super()._begin(text)
        if self.repositioning:
            r, s = self.repositioner, self.state
            self.from_xy = s["eef_pos"][:2].copy()
            self.moves.append({"step": self.step, "text": text, "left": r.stage is not None, "z0": r.from_z, "grip": float(s["gripper_qpos"][0] - s["gripper_qpos"][1]), "open": 0, "leave": 0, "rise": None, "far": None, "net": None})

    def observe(self, state):
        was, n = self.leave_stage, len(self.marks)
        ev = super().observe(state)
        if was is not None:
            r, x, off = self.repositioner, self.moves[-1], float(np.linalg.norm(state["eef_pos"][:2] - self.from_xy))
            x.update(open=r.took[LET], leave=r.took[RISE], rise=r.rise, far=max(x["far"] or 0.0, off), net=off)
        if ev is not None and len(self.marks) == n:                 # 没退开交还的，也不经过 Recorded
            self._mark(ev)
        return ev


class LeaveLog(nf.FlowLog):
    def __init__(self, scene, goals):
        super().__init__(scene, goals)
        self.more = [goals[x] for x in PREDS]

    def before_layer(self, mid, inner, action, cmd):
        super().before_layer(mid, inner, action, cmd)
        r = inner.repositioner
        self._add(leave_phase=np.int8(0 if mid.own else STAGE[inner.leave_stage]), leave_z0=np.float64(r.from_z or 0.0), leave_known=r.from_z is not None, leave_past=bool(r.past))

    def after_step(self, state, count):
        super().after_step(state, count)
        self._add(leave_pred=np.array([bool(self.scene.check(g)) for g in self.more]))


class Script(nf.Script):
    """报做完以后过 cell.pause 步才说下一句；是 0 就和 R 的一样，当步说。"""

    def on_event(self, ev):
        out = super().on_event(ev)
        if ev.kind == "done" and self.cue == ev.step:
            self.cue += getattr(self.cell, "pause", 0)
        return out


def place(scene, t, goal):
    """摆场景照 R 的 calm：场景那条指令里能动的各平移 0，落稳；什么都不挪，也不滑。"""
    return nf.Glide(al.Placed(scene, ld.LOOSE[t["instr"]], None, (), goal))


def flow(scene, kit, root, t, init, log):
    """→ (可以写进 JSON 的结果, 逐步、逐次采样的数组)。照 inflow.talk，只把中间层换成这一支的。"""
    tap = wk.Tap(kit.policy)
    eye = nf.Eye(tap, rows(scene.state_spec))
    state = scene.reset(init, seed=t["seed"])
    rig = assemble(replace(kit, policy=tap), scene, root, lambda s: scene.check(kit.goals[s]), middle=middle(t["way"], Seen), layer=Waiting)
    tap.mid, up = rig.mid, Script(rig.words, ld.cell(t["batch"], t["cell"]), eye)
    log.open_eye(eye, state)
    scene.glide_eye, scene.glide_script = eye, up
    out = drive(rig, up, scene, state, t["seed"], log=log, on_step=up.press, max_steps=ld.MOST)
    more = {"f": rig.core.f, "z0": rig.core.z0, "told": nf.strip(up.told), "heard": nf.strip(up.heard), "limit": ld.MOST, "n_obs_steps": kit.cfg.n_obs_steps, "n_action_steps": kit.cfg.n_action_steps}
    mine = {"feeds": tap.rows, "calls": tap.calls, "lines": list(eye.lines.values()), "dropped": eye.lost, "diary": None, "slid": scene.glide_told(), "pressed": up.pressed, "picked_from": up.f, "ended": up.end}
    return dict(out, **more, **mine, moves=rig.core.moves, away=asdict(WAYS[t["way"]])), {**nf.fed(tap), "follow_chunks": np.array(tap.chunks, np.float32).reshape(-1, nf.CHUNK, 7), **scene.glide_arrays()}


if __name__ == "__main__":
    from cerebel.evaluation import leave_synth
    leave_synth.main()
