"""反事实设施增强的核心（A′ 原样搬来，scripts/augment_fixtures.py 与 scripts/demogen.py 的 G2 设施增强 F 共用）。

只改示教里"没动过"的设施关节，逐帧设状态重新读标记点与设施关节，检查三项拒绝条件（主原因按优先级）：
  原有支撑接触  原始帧里任何物体或机器人接触被改关节带动的刚体
  新增接触      改后出现原始帧里没有的接触
  目标谓词      改后片段第一帧的目标谓词为真，或片段结束时为假
需要 LIBERO 场景（经 scene.physics 取仿真），但导入本模块不载入 LIBERO。设计与结果见 docs/experiments/fixtures.md、docs/demogen/g2.md。
"""
import numpy as np

from cerebel.envs.libero.specs import JOINTS, OBJECTS, SITES

UNMOVED_TOL = {"slide": 0.005, "hinge": 0.05}                       # 片段内变化小于它算"没动过"（米 / 弧度）
REASONS = ("support_contact", "new_contact", "goal_predicate")      # 主原因的优先级从高到低
REASON_ZH = {"support_contact": "原有支撑接触", "new_contact": "新增接触", "goal_predicate": "目标谓词"}


class FixtureAugmenter:
    """一个场景上的增强工具：给定示教 states、片段区间、关节和新值，逐帧检查并读出改后的标记点与设施关节。"""

    def __init__(self, scene):
        self.scene = scene
        m, ph = self.model, scene.physics                          # LIBERO / MuJoCo 专用的入口
        chains = [self._chain(b) for b in range(m.nbody)]
        subtree = lambda b0: {b for b in range(m.nbody) if b0 in chains[b]}
        self.partner = {}                                           # 刚体 → "robot" / 物体名（接触检查的对象）
        for b in subtree(m.body_name2id(ph.robot_root_body())):
            self.partner[b] = "robot"
        for o in OBJECTS:
            for b in subtree(m.body_name2id(ph.object_root_body(o))):
                self.partner[b] = o
        self.joint = {}
        for j in JOINTS:
            jid = m.joint_name2id(j)
            self.joint[j] = {"qpos": 1 + int(m.jnt_qposadr[jid]),             # 展平状态 = [time, qpos, qvel]
                             "qvel": 1 + m.nq + int(m.jnt_dofadr[jid]),
                             "kind": {2: "slide", 3: "hinge"}[int(m.jnt_type[jid])],
                             "bodies": subtree(int(m.jnt_bodyid[jid]))}       # 这个关节带动的刚体（子树）

    @property
    def sim(self):                                                  # 每次重新取：scene.reset 会重建仿真
        return self.scene.physics.sim

    @property
    def model(self):
        return self.sim.model

    def _chain(self, b):
        out = [b]
        while b != 0:
            b = int(self.model.body_parentid[b])
            out.append(b)
        return out

    def _set(self, flat):
        self.sim.set_state_from_flattened(flat)
        self.sim.forward()

    def touching(self, joint):
        """当前状态下与 joint 带动的刚体接触的机器人 / 物体（标签集合）。所有 geom 的 margin 为 0，接触表里的都是真接触。"""
        d, m, bodies = self.sim.data, self.model, self.joint[joint]["bodies"]
        out = set()
        for c in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for a, b in ((b1, b2), (b2, b1)):
                if a in bodies and b in self.partner:
                    out.add(self.partner[b])
        return out

    def read(self):
        """当前状态的 7 个标记点位置与 4 个设施关节（与 envs/libero/scene.py 的 read_state 同一套读法）。"""
        d = self.sim.data
        return (np.stack([d.get_site_xpos(s).copy() for s in SITES]),
                np.array([float(d.get_joint_qpos(j)) for j in JOINTS]))

    def modified(self, flat, joint, value):
        """展平状态里把 joint 改成 value（None = 不改）。返回新数组。"""
        flat = np.array(flat, copy=True)
        if value is not None:
            flat[self.joint[joint]["qpos"]] = value
            flat[self.joint[joint]["qvel"]] = 0.0
        return flat

    def check(self, states, start, n, end, joint, values, goal):
        """片段 states[start:start+n]（目标在 states[end] 判断）里把 joint 分别改成 values 中的每个值。

        返回列表，每项 {"value", "ok", "flags", "partners", "site_pos" [n,7,3], "fixture_qpos" [n,4]}。
        原始帧的接触与 value 无关，只算一次。
        """
        frames = list(range(start, start + n)) + ([end] if end >= start + n else [])
        support = {t: self.touching_at(states[t], joint) for t in frames}
        out = []
        for v in values:
            flags = dict.fromkeys(REASONS, False)
            partners = set()
            site_pos, fix = [], []
            g_start = g_end = None
            for t in frames:
                if support[t]:
                    flags["support_contact"] = True
                    partners |= support[t]
                self._set(self.modified(states[t], joint, v))
                new = self.touching(joint) - support[t]
                if new:
                    flags["new_contact"] = True
                    partners |= new
                if t == start:
                    g_start = self.scene.check(goal)
                if t == end:
                    g_end = self.scene.check(goal)
                if t < start + n:
                    sp, fq = self.read()
                    site_pos.append(sp)
                    fix.append(fq)
            flags["goal_predicate"] = bool(g_start) or not g_end
            out.append({"value": v, "ok": not any(flags.values()), "flags": flags, "partners": sorted(partners),
                        "site_pos": np.stack(site_pos), "fixture_qpos": np.stack(fix)})
        return out

    def touching_at(self, flat, joint):
        self._set(flat)
        return self.touching(joint)

    def goal_ok(self, states, start, end, goal):
        """原片段本身：第一帧目标谓词为假、结束帧为真。"""
        self._set(states[start])
        g0 = self.scene.check(goal)
        self._set(states[end])
        return not g0 and self.scene.check(goal)


def segment_end(start, n, T):
    """判断目标用的帧：片段后一帧（任务 3 第一段 = split_frame）；片段到示教结尾时用最后一帧。"""
    return start + n if start + n < T else T - 1


def primary_reason(flags):
    return next((r for r in REASONS if flags[r]), None)


if __name__ == "__main__":                                          # 自检：python -m cerebel.demogen.fixaug（不需要 LIBERO）
    assert segment_end(0, 10, 50) == 10 and segment_end(40, 10, 50) == 49
    assert primary_reason({"support_contact": False, "new_contact": True, "goal_predicate": True}) == "new_contact"
    assert primary_reason(dict.fromkeys(REASONS, False)) is None
    print("demogen.fixaug 自检通过")
