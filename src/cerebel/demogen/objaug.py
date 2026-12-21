"""物体状态增强的核心（原物体增强原样搬来，scripts/augment_objects.py 与 scripts/demogen.py 的 G2 物体增强 B 共用）。

只改片段里"没被移动过"的一个物体的位姿：S1 投放或 S2 其他技能终态 → 物理放稳（只让这个物体动）→ 逐帧设状态检查
（主原因按优先级：机械臂接触、物体接触、设施部件接触、支撑件移动、目标谓词）。
需要 LIBERO 场景（经 scene.physics 取仿真），但导入本模块不载入 LIBERO、h5py、cerebel.data（collect_sources 用到时在函数里导入）。
设计与结果见 docs/experiments/objects.md、docs/demogen/g2.md。
"""
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import ROOT
from cerebel.envs.libero.specs import OBJECTS

RAW_DIR = ROOT / "data/LIBERO-datasets/libero_goal"
SUPPORT_MOVE_TOL = 0.001                                            # 支撑件在片段中的位移上限（米）
FELL_MARGIN = 0.05                                                  # 低于所有物体最低点这么多 = 掉下桌面（米）
RAY_TOP = 3.0                                                       # 射线起点高度（米）
DROP_DRAWS = 100                                                    # S1：设施附近的高斯最多抽几次（落在投放区外就重抽）
REASONS = ("robot_contact", "object_contact", "fixture_contact", "support_moved", "goal_predicate")
SAMPLE_FAIL = ("no_source", "out_of_region", "ray_miss", "ray_robot", "unstable", "not_settled", "fell_off", "no_support",
               "settle_robot", "settle_object")
ZH = {"out_of_region": "设施附近抽不到投放区内的点", "robot_contact": "机械臂接触", "object_contact": "物体接触", "fixture_contact": "设施部件接触",
      "support_moved": "支撑件移动", "goal_predicate": "目标谓词", "no_source": "无可用终态", "ray_miss": "射线未命中",
      "ray_robot": "射线落在机械臂上", "unstable": "放稳时发散", "not_settled": "放不稳", "fell_off": "掉下桌面",
      "no_support": "无支撑", "settle_robot": "放稳后碰机械臂", "settle_object": "放稳后碰物体"}


def wxyz_to_xyzw(q):
    return np.asarray(q)[[1, 2, 3, 0]]


def xyzw_to_wxyz(q):
    return np.asarray(q)[[3, 0, 1, 2]]


def tilt_deg(q_xyzw):
    """物体 z 轴与竖直方向的夹角（度）。"""
    return float(np.degrees(np.arccos(np.clip(Rotation.from_quat(q_xyzw).as_matrix()[2, 2], -1, 1))))


class ObjectAugmenter:
    """一个场景上的增强工具：放稳、两种采样、逐帧检查。"""

    def __init__(self, scene):
        self.scene = scene
        m, ph = self.model, scene.physics                          # LIBERO / MuJoCo 专用的入口
        parent = [int(m.body_parentid[b]) for b in range(m.nbody)]
        root = [b for b in range(m.nbody)]
        for b in range(m.nbody):                                    # 每个刚体的根刚体（世界的直接子刚体）
            while parent[root[b]] != 0:
                root[b] = parent[root[b]]
        self.root = root
        subtree = lambda b0: {b for b in range(m.nbody) if self._is_desc(b, b0, parent)}
        self.robot = subtree(m.body_name2id(ph.robot_root_body()))
        self.obj = {}
        for o in OBJECTS:
            rb = m.body_name2id(ph.object_root_body(o))
            jid = int(m.body_jntadr[rb])
            assert int(m.jnt_type[jid]) == 0, f"{o} 的根刚体不是自由关节"
            bodies = subtree(rb)
            self.obj[o] = {"root": rb, "bodies": bodies, "qadr": int(m.jnt_qposadr[jid]), "vadr": int(m.jnt_dofadr[jid]),
                           "geoms": [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies]}
        self.obj_body = {b: o for o, v in self.obj.items() for b in v["bodies"]}
        self.fixture_root = {name: m.body_name2id(root) for name, root in ph.fixture_roots().items()}
        self.fixture_of_root = {r: name for name, r in self.fixture_root.items()}

    @staticmethod
    def _is_desc(b, b0, parent):
        while True:
            if b == b0:
                return True
            if b == 0:
                return False
            b = parent[b]

    @property
    def sim(self):                                                  # 每次重新取：scene.reset 会重建仿真
        return self.scene.physics.sim

    @property
    def model(self):
        return self.sim.model

    # ---------------- 状态 ----------------
    def _set(self, flat):
        self.sim.set_state_from_flattened(flat)
        self.sim.forward()

    def placed(self, flat, o, pose):
        """展平状态里把物体 o 换成 pose（[pos 3, quat wxyz 4]，None = 不换），速度清零。返回新数组。"""
        flat = np.array(flat, copy=True)
        if pose is not None:
            a, v, nq = self.obj[o]["qadr"], self.obj[o]["vadr"], self.model.nq
            flat[1 + a:1 + a + 7] = pose
            flat[1 + nq + v:1 + nq + v + 6] = 0.0
        return flat

    def read_objects(self):
        """4 个物体的位置 [4,3] 与朝向 [4,4] xyzw（与 LIBERO 的观测、envs/libero/scene.py 的 read_state 同一套读法）。"""
        d = self.sim.data
        return (np.stack([np.array(d.body_xpos[self.obj[o]["root"]]) for o in OBJECTS]),
                np.stack([wxyz_to_xyzw(np.array(d.body_xquat[self.obj[o]["root"]])) for o in OBJECTS]))

    def partners(self, o):
        """当前状态下与物体 o 接触的刚体（不含它自己）。所有 geom 的 margin 为 0，接触表里的都是真接触。"""
        d, m, own = self.sim.data, self.model, self.obj[o]["bodies"]
        out = set()
        for c in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if b1 in own and b2 not in own:
                out.add(b2)
            elif b2 in own and b1 not in own:
                out.add(b1)
        return out

    def label(self, b):
        """刚体的标签：robot / 物体名 / 设施名:刚体名 / 其他根刚体名（桌面等）。"""
        if b in self.robot:
            return "robot"
        if b in self.obj_body:
            return self.obj_body[b]
        name = self.model.body_id2name(b)
        fx = self.fixture_of_root.get(self.root[b])
        return f"{fx}:{name}" if fx else self.model.body_id2name(self.root[b]) or "world"

    def fixture_pose(self, name):
        """设施根刚体的位姿（pos, quat wxyz）：根刚体是世界的直接子刚体，model.body_pos/body_quat 就是世界位姿。"""
        r = self.fixture_root[name]
        return np.array(self.model.body_pos[r]), np.array(self.model.body_quat[r])

    def support_frame(self, partners):
        """一组接触刚体 → 支撑坐标系：（设施名 或 None = 世界系，说明）；只接触自由物体 / 悬空时返回 (False, 说明)。"""
        rest = {b for b in partners if b not in self.robot}
        if not rest:
            return False, "悬空或只被夹着"
        if any(b in self.obj_body for b in rest):
            if all(b in self.obj_body for b in rest):
                return False, "支撑是自由物体"
            rest = {b for b in rest if b not in self.obj_body}
        fx = sorted({self.fixture_of_root[self.root[b]] for b in rest if self.root[b] in self.fixture_of_root})
        if len(fx) == 1:
            return fx[0], "设施"
        return None, "桌面" if not fx else "多个设施（用世界系）"

    # ---------------- 放稳 ----------------
    def settle(self, flat0, o, pose, settle_max):
        """在 flat0 上把 o 放到 pose，只让它动，直到静止。返回 (放稳后的位姿, 原因, 支撑刚体集合)。"""
        import mujoco
        self._set(self.placed(flat0, o, pose))
        m, d = self.scene.physics.mj_model, self.scene.physics.mj_data
        a, v = self.obj[o]["qadr"], self.obj[o]["vadr"]
        q_ref = d.qpos.copy()
        keep_q = np.ones(m.nq, bool)
        keep_q[a:a + 7] = False
        keep_v = np.ones(m.nv, bool)
        keep_v[v:v + 6] = False
        calm = 0
        for step in range(settle_max):
            mujoco.mj_step(m, d)
            d.qpos[keep_q] = q_ref[keep_q]                          # 机械臂、其他物体、设施关节保持原样
            d.qvel[keep_v] = 0.0
            vel = d.qvel[v:v + 6]
            if not np.all(np.isfinite(vel)) or np.abs(vel).max() > 50.0:
                return None, "unstable", None
            calm = calm + 1 if (np.linalg.norm(vel[:3]) < 5e-3 and np.linalg.norm(vel[3:]) < 5e-2) else 0
            if step >= 100 and calm >= 50:
                break
        else:
            return None, "not_settled", None
        settled = d.qpos[a:a + 7].copy()
        settled[3:] /= np.linalg.norm(settled[3:])
        self._set(self.placed(flat0, o, settled))                   # 用放稳后的位姿重新设状态，再看接触
        floor = min(np.array(self.sim.data.body_xpos[self.obj[x]["root"]])[2] for x in OBJECTS if x != o) - FELL_MARGIN
        if settled[2] < floor:
            return None, "fell_off", None
        part = self.partners(o)
        if not part:
            return None, "no_support", None
        if part & self.robot:
            return None, "settle_robot", None
        if any(b in self.obj_body for b in part):
            return None, "settle_object", None
        return settled, None, part

    # ---------------- 采样 ----------------
    def sample_s1(self, rng, flat0, o, args):
        """投放：返回 (pose, 原因)。"""
        import mujoco
        self._set(flat0)
        d = self.sim.data
        lo, hi = np.asarray(args.drop_lo), np.asarray(args.drop_hi)   # 投放区：训练数据里物体出现过的 xy 范围
        if rng.random() < args.fixture_bias:
            c = np.array(d.body_xpos[list(self.fixture_root.values())[rng.integers(len(self.fixture_root))]])[:2]
            for _ in range(DROP_DRAWS):                             # 截断高斯：落到投放区外就重抽
                xy = c + rng.normal(0.0, args.fixture_sigma, 2)
                if np.all(xy >= lo) and np.all(xy <= hi):
                    break
            else:
                return None, "out_of_region"
        else:
            xy = rng.uniform(lo, hi)
        q0 = self.placed(flat0, o, None)[1 + self.obj[o]["qadr"] + 3:1 + self.obj[o]["qadr"] + 7]
        m, dd = self.scene.physics.mj_model, self.scene.physics.mj_data
        radius = max(np.linalg.norm(dd.geom_xpos[g] - dd.xpos[self.obj[o]["root"]]) + m.geom_rbound[g] for g in self.obj[o]["geoms"])
        a = self.obj[o]["qadr"]
        dd.qpos[a:a + 3] = [0.0, 0.0, -10.0]                         # 先把物体移到远处，射线不会打到它自己
        mujoco.mj_forward(m, dd)
        geomid = np.zeros(1, np.int32)
        pnt, vec = np.array([xy[0], xy[1], RAY_TOP]), np.array([0.0, 0.0, -1.0])
        dist = mujoco.mj_ray(m, dd, pnt, vec, np.array([1, 0, 0, 0, 0, 0], np.uint8), 1, -1, geomid)   # 只看碰撞组 0
        if dist < 0:
            dist = mujoco.mj_ray(m, dd, pnt, vec, None, 1, -1, geomid)
        if dist < 0:
            return None, "ray_miss"
        if int(m.geom_bodyid[geomid[0]]) in self.robot:
            return None, "ray_robot"
        yaw = Rotation.from_rotvec([0, 0, rng.uniform(-np.pi, np.pi)])
        phi = rng.uniform(-np.pi, np.pi)
        tilt = Rotation.from_rotvec(np.array([np.cos(phi), np.sin(phi), 0.0]) * rng.uniform(0, np.radians(args.tilt_max_deg)))
        q = (tilt * yaw * Rotation.from_quat(wxyz_to_xyzw(q0))).as_quat()
        return np.concatenate([[xy[0], xy[1], RAY_TOP - dist + radius + 0.01], xyzw_to_wxyz(q)]), None

    def sample_s2(self, rng, source, args):
        """其他技能终态：source = {"fixture", "rel_pos", "rel_quat"(xyzw)}，换算到当前场景，加抖动。返回 (pose, 原因)。"""
        if source["fixture"] is None:
            p, R = np.array(source["rel_pos"]), Rotation.from_quat(source["rel_quat"])
        else:
            pf, qf = self.fixture_pose(source["fixture"])
            Rf = Rotation.from_quat(wxyz_to_xyzw(qf))
            p, R = pf + Rf.apply(source["rel_pos"]), Rf * Rotation.from_quat(source["rel_quat"])
        p = p + rng.normal(0.0, args.s2_pos_sigma, 3) + [0.0, 0.0, args.s2_lift]
        phi = rng.uniform(-np.pi, np.pi)
        R = Rotation.from_rotvec(np.array([np.cos(phi), np.sin(phi), 0.0]) * rng.normal(0.0, np.radians(args.s2_tilt_sigma_deg))) * R
        return np.concatenate([p, xyzw_to_wxyz(R.as_quat())]), None

    def end_state(self, flat, o):
        """（其他技能的）一帧里物体 o 的位姿，表示在支撑设施的根刚体坐标系下。返回 dict 或 (None, 原因)。"""
        self._set(flat)
        fx, why = self.support_frame(self.partners(o))
        if fx is False:
            return None, why
        d = self.sim.data
        p, q = np.array(d.body_xpos[self.obj[o]["root"]]), wxyz_to_xyzw(np.array(d.body_xquat[self.obj[o]["root"]]))
        if fx is None:
            return {"fixture": None, "rel_pos": p.tolist(), "rel_quat": q.tolist(), "support": why}, None
        pf, qf = self.fixture_pose(fx)
        Rf = Rotation.from_quat(wxyz_to_xyzw(qf))
        return {"fixture": fx, "rel_pos": Rf.inv().apply(p - pf).tolist(),
                "rel_quat": (Rf.inv() * Rotation.from_quat(q)).as_quat().tolist(), "support": why}, None

    # ---------------- 逐帧检查 ----------------
    def check(self, states, start, n, end, o, pose, goal):
        """片段 states[start:start+n]（目标在 states[end] 判断）里把 o 换成 pose（None = 不换）。

        支撑集 = 第一帧换完后与 o 接触的刚体（放稳就是在第一帧上做的）。返回
        {"ok", "flags", "partners"(标签), "support"(标签), "support_move"(米), "obj_pos" [n,4,3], "obj_quat" [n,4,4]}。
        """
        frames = list(range(start, start + n)) + ([end] if end >= start + n else [])
        flags = dict.fromkeys(REASONS, False)
        bad, pos, quat = set(), [], []
        support, ref, move = None, None, 0.0
        g_start = g_end = None
        for t in frames:
            self._set(self.placed(states[t], o, pose))
            part = self.partners(o)
            if support is None:
                support = {b for b in part if b not in self.robot and b not in self.obj_body}
                ref = {b: np.array(self.sim.data.body_xpos[b]) for b in support}
            for b in part:
                if b in self.robot:
                    flags["robot_contact"] = True
                    bad.add(b)
                elif b in self.obj_body:
                    flags["object_contact"] = True
                    bad.add(b)
                elif b not in support:
                    flags["fixture_contact"] = True
                    bad.add(b)
            for b in support:
                move = max(move, float(np.linalg.norm(np.array(self.sim.data.body_xpos[b]) - ref[b])))
            if t == start:
                g_start = self.scene.check(goal)
            if t == end:
                g_end = self.scene.check(goal)
            if t < start + n:
                p, q = self.read_objects()
                pos.append(p)
                quat.append(q)
        flags["support_moved"] = move >= SUPPORT_MOVE_TOL
        flags["goal_predicate"] = bool(g_start) or not g_end
        return {"ok": not any(flags.values()), "flags": flags, "partners": sorted({self.label(b) for b in bad}),
                "support": sorted({self.label(b) for b in support}), "support_move": move,
                "obj_pos": np.stack(pos), "obj_quat": np.stack(quat)}

    def goal_ok(self, states, start, end, goal):
        """原片段本身：第一帧目标谓词为假、结束帧为真。"""
        self._set(states[start])
        g0 = self.scene.check(goal)
        self._set(states[end])
        return not g0 and self.scene.check(goal)


def segment_end(start, n, T):
    """判断目标用的帧：片段后一帧（任务 3 第一段 = split_frame）；片段到示教结尾时用最后一帧。"""
    return start + n if start + n < T else T - 1


def primary(flags):
    return next((r for r in REASONS if flags[r]), None)


def collect_sources(train, instructions, args):
    """S2 的来源：每个物体在各训练片段最后一帧的位姿（只取它在该片段里移动过 ≥ 1 厘米的），表示在支撑设施坐标系下。"""
    import h5py
    from cerebel.config import Config
    from cerebel.envs.libero import LiberoGoalScene, task_id_by_name
    from cerebel.evaluation.diagnostics import OBJ_UNMOVED_TOL           # 非目标物体的数据规则（与 run_chain 的诊断相同；会载入 cerebel.data，所以在函数里导入）
    sources, skipped = defaultdict(list), Counter()
    by_task = defaultdict(list)
    for s in train:
        by_task[s["task"]].append(s)
    with h5py.File(Config().states_path, "r") as ext:
        for task, segs in by_task.items():
            moved = []
            for s in segs:
                p = ext[task][s["demo"]]["obj_pos"][s["start"]:s["start"] + len(s["action"])]
                for i, o in enumerate(OBJECTS):
                    if np.linalg.norm(p[:, i] - p[0, i], axis=-1).max() >= OBJ_UNMOVED_TOL:
                        moved.append((s, o))
            if not moved:
                continue
            aug = ObjectAugmenter(LiberoGoalScene(task_id_by_name(task)))
            with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as raw:
                for s, o in moved:
                    d = raw["data"][s["demo"]]
                    aug.scene.use_demo_fixtures(d.attrs["model_file"])
                    t = s["start"] + len(s["action"]) - 1
                    r, why = aug.end_state(d["states"][t], o)
                    if r is None:
                        skipped[(o, why)] += 1
                        continue
                    r.update(object=o, instruction=instructions[s["instr"]], source=f"{task}/{s['demo']}@{s['start']}")
                    sources[o].append(r)
            aug.scene.close()
    return sources, skipped

if __name__ == "__main__":                                          # 自检：python -m cerebel.demogen.objaug（不需要 LIBERO）
    assert segment_end(0, 10, 50) == 10 and segment_end(40, 10, 50) == 49
    assert primary(dict(zip(REASONS, (False, True, True, False, True)))) == "object_contact"
    assert primary(dict.fromkeys(REASONS, False)) is None
    q = np.array([0.1, 0.2, 0.3, 0.9])
    assert np.array_equal(xyzw_to_wxyz(wxyz_to_xyzw(q)), q)
    assert abs(tilt_deg([0, 0, 0, 1])) < 1e-12 and abs(tilt_deg(Rotation.from_rotvec([np.pi / 2, 0, 0]).as_quat()) - 90) < 1e-9
    print("demogen.objaug 自检通过")
