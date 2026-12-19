"""物体状态增强：只改片段里"没被移动过"的一个物体的位姿，逐帧设状态检查接触与目标谓词（与 A′ 同一套做法）。

    python -u scripts/augment_objects.py                     # → data/cerebel/libero_goal_states_objaug.hdf5 + _stats.json
    python -u scripts/augment_objects.py --tasks open_the_middle_drawer_of_the_cabinet --out /tmp/x.hdf5   # 只处理部分任务（试跑）
    python -u scripts/augment_objects.py --coverage data/cerebel/libero_goal_states_objaug.hdf5            # 只读：覆盖统计

为什么：C3（酒瓶放到酒架 → 打开中层抽屉）里，"打开中层抽屉"的训练数据中酒瓶从没在酒架上，策略遇到这个状态就变差
（CLAUDE.md"C3 第二步"）。A′ 只增强设施关节，这里对物体做同样的反事实增强。

做法（不开环重放动作——CLAUDE.md 已验证开环重放会累积误差）：
  1. 非目标物体：与 run_chain.py --reset_unmoved_objects 同一条数据规则（直接导入 unmoved_objects）——该原子指令的每个
     训练片段里，物体相对片段第一帧的最大位移都 < 1 厘米。按原子指令划分（任务 3 的两段分开）。
  2. 每个（训练片段, 非目标物体）生成 --per_object 个变体，每个变体以概率 --s2_frac 用 S2，否则用 S1；
     同一种采样最多试 --max_attempts 次，直到被接受。
       S1 投放：投放区 = 训练数据里物体出现过的 xy 范围（全部训练片段、全部物体、全部帧的并集，与 set 模态共享归一化
          统计量的口径一致）。xy 以 --fixture_bias 的概率取某个设施根刚体附近（高斯，σ = --fixture_sigma，落到投放区外就重抽，
          即截断高斯），否则在投放区里均匀取；朝向 = 原朝向先随机偏航、再绕随机水平轴倾斜（≤ --tilt_max_deg）；
          从高处向下打射线找到表面，物体放在表面上方（包围半径 + 1 厘米）。
       S2 其他技能终态：物体 o 在其他指令的训练片段最后一帧的位姿（只取 o 在该片段里移动过 ≥ 1 厘米的）。位姿表示在它当时
          接触的支撑设施的根刚体坐标系下（只接触桌面时用世界系；只接触别的自由物体、或悬空 / 被夹着时不用），换算到目标示教
          场景里同一设施的位置；再加抖动：位置各坐标 N(0, --s2_pos_sigma)，绕随机水平轴倾斜 N(0, --s2_tilt_sigma_deg)，
          再抬高 --s2_lift 避免一开始就穿透。
     然后物理放稳：在片段第一帧的状态上（先恢复该示教的设施摆放），只让这个物体动，其他自由度每步复原、速度清零，
     直到连续 50 步速度很小（至少 100 步，最多 --settle_max 步）。放稳后必须有支撑，且不接触机械臂或其他自由物体，
     没掉下桌面。支撑集 = 放稳后与它接触的刚体。
  3. 逐帧检查：片段每一帧取原状态，只把这个物体换成放稳后的位姿（速度 0），forward 一次。拒绝条件（主原因按此优先级）：
       机械臂接触    任何一帧接触机械臂（含夹爪）
       物体接触      任何一帧接触别的自由物体
       设施部件接触  任何一帧接触支撑集以外的刚体（如拉开的抽屉撞上它）
       支撑件移动    支撑集里的刚体在片段中位移 ≥ 1 毫米（如搁在抽屉上、抽屉被拉开）
       目标谓词      片段第一帧目标为真，或结束帧为假（与 A′ 相同：结束 = 片段后一帧；整条示教的片段为最后一帧）
  4. 物体位姿在整个片段里不变；没有任何东西与它有片段外的相互作用，所以其他原始量和动作都取原片段。
     变体存这一段每帧重新读出的 obj_pos、obj_quat（与 envs/libero/scene.py 的 read_state 同一套读法：根刚体 body_xpos、body_xquat→xyzw）。
只处理训练集片段（与 train_libero.py 相同的划分）。

输出 hdf5（与 augment_fixtures.py 同一种布局，load_variants 可以直接读）：/{任务}/{示教}/s{片段起点}/v{k}/{obj_pos, obj_quat}；
片段组属性：指令、起点、长度、结束帧、非目标物体；变体属性：物体、采样方式、支撑、来源（S2）、放稳后的位姿、高度、倾斜角。
统计存到同名的 _stats.json。
"""
import argparse
import json
import os
import time
from collections import Counter, defaultdict

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import ROOT, Config
from cerebel.data.libero_goal import load_segments, split_by_demo
from cerebel.envs.libero import OBJECTS, LiberoGoalScene, instruction_specs, task_id_by_name
from cerebel.evaluation.diagnostics import OBJ_UNMOVED_TOL, unmoved_objects   # 非目标物体的数据规则（与 run_chain 的诊断相同）

RAW_DIR = ROOT / "data/LIBERO-datasets/libero_goal"
OUT = ROOT / "data/cerebel/libero_goal_states_objaug.hdf5"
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
ON_RACK_Z = 1.10                                                    # 覆盖统计：酒瓶高于它且支撑是酒架 = 在酒架上（米）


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


def coverage(path, instructions_target="open the middle drawer of the cabinet"):
    """已生成文件的覆盖统计：按采样方式 × 物体的支撑分布；"打开中层抽屉"片段里酒瓶变体在酒架上的比例与倾斜分布。"""
    rows = []
    with h5py.File(path, "r") as f:
        for task in f:
            for demo in f[task]:
                for sname, g in f[task][demo].items():
                    for v in g.values():
                        a = dict(v.attrs)
                        rows.append(dict(instruction=g.attrs["instruction"], object=a["object"], sampler=a["sampler"],
                                         support=json.loads(a["support"]), z=float(a["height"]), tilt=float(a["tilt_deg"])))
    print(f"\n== 覆盖统计（{path}，共 {len(rows)} 个变体）")
    sup = defaultdict(Counter)
    for r in rows:
        fx = sorted({s.split(":")[0] for s in r["support"]})
        sup[(r["sampler"], r["object"])]["+".join(fx)] += 1
    for k in sorted(sup):
        print(f"  {k[0]} {k[1]:20s} 支撑：{dict(sup[k].most_common())}")
    bins = [0, 30, 50, 58, 62, 70, 90, 180]
    for smp in ("S1", "S2", "全部"):
        b = [r for r in rows if r["instruction"] == instructions_target and r["object"] == "wine_bottle_1"
             and (smp == "全部" or r["sampler"] == smp)]
        rack = [r for r in b if r["z"] > ON_RACK_Z and any(s.startswith("wine_rack_1") for s in r["support"])]
        hist = np.histogram([r["tilt"] for r in rack], bins=bins)[0].tolist()
        print(f"  打开中层抽屉 × 酒瓶 × {smp}：{len(b)} 个变体，在酒架上（支撑含酒架且高度 > {ON_RACK_Z} 米）{len(rack)} 个"
              f"（{len(rack) / max(len(b), 1):.0%}）；其倾斜角分布 {dict(zip([f'{a}~{c}°' for a, c in zip(bins[:-1], bins[1:])], hist))}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_object", type=int, default=2)            # 每个（片段, 非目标物体）几个变体
    ap.add_argument("--s2_frac", type=float, default=0.5)           # 用 S2 的概率
    ap.add_argument("--max_attempts", type=int, default=10)         # 每个变体同一种采样最多试几次
    ap.add_argument("--tilt_max_deg", type=float, default=90.0)     # S1：最大初始倾斜
    ap.add_argument("--fixture_bias", type=float, default=0.5)      # S1：取设施附近的概率
    ap.add_argument("--fixture_sigma", type=float, default=0.05)    # S1：设施附近的高斯 σ（米）
    ap.add_argument("--s2_pos_sigma", type=float, default=0.01)     # S2：位置抖动 σ（米）
    ap.add_argument("--s2_tilt_sigma_deg", type=float, default=10.0)   # S2：倾斜抖动 σ（度）
    ap.add_argument("--s2_lift", type=float, default=0.01)          # S2：抬高（米）
    ap.add_argument("--settle_max", type=int, default=3000)         # 放稳的最大物理步数
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_val_demos", type=int, default=2)           # 与 train_libero.py 相同的划分
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--tasks", default=None)                        # 只处理这些任务（逗号分隔），试跑用；S2 的来源仍用全部任务
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--coverage", default=None)                     # 只读：已生成文件的覆盖统计
    args = ap.parse_args()
    if args.coverage:
        coverage(args.coverage)
        return
    if os.path.exists(args.out):                                    # 不覆盖已有结果
        raise SystemExit(f"{args.out} 已存在，请换一个 --out 或先手动移走")
    stats_path = os.path.splitext(args.out)[0] + "_stats.json"

    cfg = Config()
    segments, instructions, _ = load_segments(cfg)
    train, _ = split_by_demo(segments, args.n_val_demos, args.split_seed)
    goal_of = {s["text"]: s["goal"] for s in instruction_specs()}
    unmoved = unmoved_objects(cfg, args.n_val_demos, args.split_seed)
    allpos = np.concatenate([s["obs"][:, :36].reshape(-1, len(OBJECTS), 9)[:, :, :3].reshape(-1, 3) for s in train])   # 72 维布局
    args.drop_lo, args.drop_hi = allpos[:, :2].min(0).tolist(), allpos[:, :2].max(0).tolist()
    print(f"S1 投放区（训练数据里物体出现过的 xy 范围）：x {args.drop_lo[0]:.3f}~{args.drop_hi[0]:.3f}，"
          f"y {args.drop_lo[1]:.3f}~{args.drop_hi[1]:.3f} 米", flush=True)
    t0 = time.time()
    sources, src_skipped = collect_sources(train, instructions, args)
    print("非目标物体（每条指令）：" + "；".join(f"{t[:28]}…{[v['object'] for v in unmoved[t].values()]}" for t in instructions))
    print("S2 来源（物体：可用终态数；按支撑）：" + "；".join(
        f"{o} {len(v)} {dict(Counter(s['fixture'] or s['support'] for s in v))}" for o, v in sources.items())
          + f"；跳过 {dict(src_skipped)}；{time.time() - t0:.0f}s", flush=True)
    work = [s for s in train if not args.tasks or s["task"] in set(args.tasks.split(","))]
    by_task = defaultdict(list)
    for s in work:
        by_task[s["task"]].append(s)
    tasks_all = sorted({s["task"] for s in segments})

    stats = defaultdict(lambda: {"slots": 0, "filled": 0, "attempts": 0, "accepted": 0, "reasons": Counter(),
                                 "flags": Counter(), "partners": Counter(), "support": Counter()})
    skipped, n_variants = [], []
    with h5py.File(args.out, "w") as out:
        out.attrs.update(source=cfg.states_path, n_val_demos=args.n_val_demos, split_seed=args.split_seed,
                         args=json.dumps(vars(args)), objects=json.dumps(OBJECTS), created=time.strftime("%Y-%m-%d %H:%M:%S"))
        for task, segs in by_task.items():
            aug = ObjectAugmenter(LiberoGoalScene(task_id_by_name(task)))
            with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as raw:
                for s in sorted(segs, key=lambda s: (int(s["demo"].split("_")[1]), s["start"])):
                    d = raw["data"][s["demo"]]
                    aug.scene.use_demo_fixtures(d.attrs["model_file"])
                    states = d["states"][()]
                    text, start, n = instructions[s["instr"]], s["start"], len(s["action"])
                    end = segment_end(start, n, len(states))
                    if not aug.goal_ok(states, start, end, goal_of[text]):   # 原片段本身不满足目标谓词：跳过
                        skipped.append(f"{task}/{s['demo']}@{start}")
                        continue
                    targets = [v["object"] for v in unmoved[text].values()]
                    g = out.require_group(f"{task}/{s['demo']}").create_group(f"s{start}")
                    g.attrs.update(instruction=text, start=start, length=n, end=end, non_target=json.dumps(targets))
                    k = 0
                    for o in targets:
                        cand = [x for x in sources.get(o, []) if x["instruction"] != text]   # 其他指令的终态
                        for slot in range(args.per_object):
                            rng = np.random.default_rng([args.seed, tasks_all.index(task), int(s["demo"].split("_")[1]),
                                                         start, OBJECTS.index(o), slot])
                            smp = "S2" if rng.random() < args.s2_frac else "S1"
                            st = stats[(text, o, smp)]
                            st["slots"] += 1
                            for _ in range(args.max_attempts):
                                st["attempts"] += 1
                                src = None
                                if smp == "S2":
                                    if not cand:
                                        st["reasons"]["no_source"] += 1
                                        break
                                    src = cand[rng.integers(len(cand))]
                                    pose, why = aug.sample_s2(rng, src, args)
                                else:
                                    pose, why = aug.sample_s1(rng, states[start], o, args)
                                if pose is None:
                                    st["reasons"][why] += 1
                                    continue
                                settled, why, _ = aug.settle(states[start], o, pose, args.settle_max)
                                if settled is None:
                                    st["reasons"][why] += 1
                                    continue
                                r = aug.check(states, start, n, end, o, settled, goal_of[text])
                                for reason, hit in r["flags"].items():
                                    st["flags"][reason] += hit
                                if not r["ok"]:
                                    st["reasons"][primary(r["flags"])] += 1
                                    for p in r["partners"]:
                                        st["partners"][p] += 1
                                    continue
                                oi = OBJECTS.index(o)
                                v = g.create_group(f"v{k}")
                                v.create_dataset("obj_pos", data=r["obj_pos"])
                                v.create_dataset("obj_quat", data=r["obj_quat"])
                                v.attrs.update(object=o, object_index=oi, sampler=smp, support=json.dumps(r["support"]),
                                               source=src["source"] if src else "", settled_pose=settled,
                                               height=float(r["obj_pos"][0, oi, 2]), tilt_deg=tilt_deg(r["obj_quat"][0, oi]))
                                k += 1
                                st["accepted"] += 1
                                st["filled"] += 1
                                st["support"]["+".join(sorted({x.split(":")[0] for x in r["support"]}))] += 1
                                break
                    g.attrs["n_variants"] = k
                    n_variants.append(k)
            aug.scene.close()
            print(f"  {task}：{len(segs)} 个片段，累计 {time.time() - t0:.0f}s", flush=True)

    # ---------------- 汇总 ----------------
    nv = np.array(n_variants)
    print(f"\n原片段本身不满足目标谓词、跳过：{len(skipped)} {skipped[:5]}")
    print(f"每个片段的变体数：平均 {nv.mean():.2f}，分布 {np.bincount(nv).tolist()}（下标 = 变体数）；共 {nv.sum()} 个变体")
    by_so = defaultdict(lambda: {"slots": 0, "filled": 0, "attempts": 0, "accepted": 0, "reasons": Counter(), "support": Counter()})
    for (text, o, smp), st in stats.items():
        b = by_so[(smp, o)]
        for key in ("slots", "filled", "attempts", "accepted"):
            b[key] += st[key]
        b["reasons"].update(st["reasons"])
        b["support"].update(st["support"])
    print("\n按采样方式 × 物体：变体填满 / 名额，接受 / 尝试；拒绝原因；最终支撑")
    for (smp, o), b in sorted(by_so.items()):
        print(f"  {smp} {o:20s} {b['filled']}/{b['slots']}，{b['accepted']}/{b['attempts']} = {b['accepted'] / max(b['attempts'], 1):.0%}；"
              + "，".join(f"{ZH[r]} {c}" for r, c in b["reasons"].most_common()) + f"；支撑 {dict(b['support'].most_common())}")
    with open(stats_path, "w") as fp:
        json.dump({"args": vars(args), "skipped": skipped, "variants_per_segment": np.bincount(nv).tolist(),
                   "total_variants": int(nv.sum()), "seconds": round(time.time() - t0),
                   "non_target": {t: [v["object"] for v in unmoved[t].values()] for t in instructions},
                   "sources": {o: len(v) for o, v in sources.items()}, "source_skipped": {f"{o}|{w}": c for (o, w), c in src_skipped.items()},
                   "by_sampler_object": {f"{s}|{o}": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in b.items()} for (s, o), b in by_so.items()},
                   "per_instruction": {f"{t}|{o}|{s}": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in st.items()}
                                       for (t, o, s), st in stats.items()}}, fp, ensure_ascii=False, indent=1)
    print(f"已保存 {args.out} 和 {stats_path}（{time.time() - t0:.0f}s）")
    coverage(args.out)


if __name__ == "__main__":
    main()
